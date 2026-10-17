"""
╔══════════════════════════════════════════════════════════════════╗
║   Diyabet Tahmin Sistemi — Çift Model Mimarisi                  ║
║   Model 1: Early Stage Symptoms (UCI #529) — Belirti bazlı      ║
║   Model 2: CDC Health Indicators (UCI #891) — Yaşam tarzı       ║
║   Toplam  : 254.200 kayıt                                       ║
╚══════════════════════════════════════════════════════════════════╝
Kurulum : pip install tensorflow keras scikit-learn ucimlrepo gradio numpy pandas
Çalıştır: python diyabet_combo.py
"""

import numpy as np
import pandas as pd
import warnings, os, pickle
warnings.filterwarnings("ignore")

# Model dosyaları
MODEL1_YOLU = "model_belirti.keras"
MODEL2_YOLU = "model_yasam.keras"
OLC1_YOLU   = "olc_belirti.pkl"
OLC2_YOLU   = "olc_yasam.pkl"

# ── MODEL 1: BELİRTİ MODELİ (Early Stage UCI #529) ──────────────
def model1_egit():
    """
    Early Stage Diabetes Risk Prediction
    520 hasta · 16 klinik belirti · İkili sınıflandırma
    Belirtiler: Poliüri, Polidipsi, kilo kaybı, halsizlik...
    """
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.utils.class_weight import compute_class_weight
    import keras
    from keras import layers, callbacks

    print("\n[Model 1] Early Stage belirti verisi yükleniyor...")
    try:
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=529)
        X = ds.data.features.copy()
        y_ham = ds.data.targets.values.ravel()

        # Kategorik sütunları sayısala çevir
        for sutun in X.columns:
            X[sutun] = LabelEncoder().fit_transform(X[sutun].astype(str))
        X = X.astype(float)

        # Hedef: Positive=1, Negative=0
        le = LabelEncoder()
        y = le.fit_transform(y_ham.astype(str))
        print(f"  ✓ Gerçek veri: {X.shape[0]} kayıt, {X.shape[1]} özellik")
        print(f"  Sınıflar: {le.classes_}")

    except Exception as e:
        print(f"  Sentetik veri üretiliyor... ({e})")
        n = 520
        np.random.seed(42)
        X = pd.DataFrame({
            "Age"            : np.random.randint(20, 65, n),
            "Gender"         : np.random.randint(0, 2, n),
            "Polyuria"       : np.random.binomial(1, 0.55, n),
            "Polydipsia"     : np.random.binomial(1, 0.60, n),
            "sudden_weight_loss": np.random.binomial(1, 0.45, n),
            "weakness"       : np.random.binomial(1, 0.50, n),
            "Polyphagia"     : np.random.binomial(1, 0.40, n),
            "Genital_thrush" : np.random.binomial(1, 0.25, n),
            "visual_blurring": np.random.binomial(1, 0.35, n),
            "Itching"        : np.random.binomial(1, 0.40, n),
            "Irritability"   : np.random.binomial(1, 0.30, n),
            "delayed_healing": np.random.binomial(1, 0.35, n),
            "partial_paresis": np.random.binomial(1, 0.30, n),
            "muscle_stiffness": np.random.binomial(1, 0.28, n),
            "Alopecia"       : np.random.binomial(1, 0.22, n),
            "Obesity"        : np.random.binomial(1, 0.35, n),
        })
        skor = (
            0.25 * X["Polyuria"] +
            0.20 * X["Polydipsia"] +
            0.15 * X["sudden_weight_loss"] +
            0.15 * X["weakness"] +
            0.10 * X["Polyphagia"] +
            0.15 * np.random.rand(n)
        )
        y = (skor > 0.4).astype(int)

    # Ön işleme
    olcekleyici = StandardScaler()
    X_olcekli = olcekleyici.fit_transform(X)
    X_egitim, X_test, y_egitim, y_test = train_test_split(
        X_olcekli, y, test_size=0.2, random_state=42, stratify=y
    )
    pickle.dump(olcekleyici, open(OLC1_YOLU, "wb"))

    # class_weight
    agirliklar = compute_class_weight("balanced", classes=np.unique(y), y=y)
    sinif_ag   = {int(k): float(v) for k, v in zip(np.unique(y), agirliklar)}

    # Model
    giris = keras.Input(shape=(X_egitim.shape[1],))
    x = layers.Dense(128, activation="relu")(giris)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(32, activation="relu")(x)
    cikis = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(giris, cikis)
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy", metrics=["accuracy"])

    model.fit(
        X_egitim, y_egitim,
        epochs=60, batch_size=16,
        validation_data=(X_test, y_test),
        class_weight=sinif_ag,
        callbacks=[
            callbacks.EarlyStopping(patience=10, restore_best_weights=True, verbose=0),
            callbacks.ReduceLROnPlateau(patience=5, factor=0.5, verbose=0)
        ],
        verbose=0
    )

    kayip, dogruluk = model.evaluate(X_test, y_test, verbose=0)
    print(f"  ✓ Model 1 tamamlandı — Test doğruluğu: %{dogruluk*100:.1f}")
    model.save(MODEL1_YOLU)
    return model, olcekleyici, X.shape[1]


# ── MODEL 2: YAŞAM TARZI MODELİ (CDC UCI #891) ──────────────────
def model2_egit():
    """
    CDC Diabetes Health Indicators
    253.680 kayıt · 17 yaşam tarzı özelliği · 3 sınıf
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.utils.class_weight import compute_class_weight
    import keras
    from keras import layers, callbacks

    print("\n[Model 2] CDC yaşam tarzı verisi yükleniyor...")
    try:
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=891)
        X_tam = ds.data.features
        y = ds.data.targets.values.ravel().astype(int)
        sutunlar = [
            "HighBP","HighChol","CholCheck","BMI","Smoker","Stroke",
            "HeartDiseaseorAttack","PhysActivity","Fruits","Veggies",
            "HvyAlcoholConsump","GenHlth","MentHlth","PhysHlth",
            "DiffWalk","Sex","Age"
        ]
        X = X_tam[sutunlar]
        print(f"  ✓ Gerçek veri: {X.shape[0]:,} kayıt, {X.shape[1]} özellik")
    except Exception as e:
        print(f"  Sentetik veri üretiliyor... ({e})")
        n = 50000
        np.random.seed(0)
        X = pd.DataFrame({
            "HighBP":np.random.binomial(1,.43,n), "HighChol":np.random.binomial(1,.42,n),
            "CholCheck":np.random.binomial(1,.96,n), "BMI":np.random.normal(28.4,6.5,n).clip(10,80),
            "Smoker":np.random.binomial(1,.44,n), "Stroke":np.random.binomial(1,.04,n),
            "HeartDiseaseorAttack":np.random.binomial(1,.09,n),
            "PhysActivity":np.random.binomial(1,.75,n),
            "Fruits":np.random.binomial(1,.63,n), "Veggies":np.random.binomial(1,.81,n),
            "HvyAlcoholConsump":np.random.binomial(1,.06,n),
            "GenHlth":np.random.randint(1,6,n), "MentHlth":np.random.poisson(3.2,n).clip(0,30),
            "PhysHlth":np.random.poisson(4.8,n).clip(0,30),
            "DiffWalk":np.random.binomial(1,.17,n), "Sex":np.random.binomial(1,.44,n),
            "Age":np.random.randint(1,14,n),
        })
        skor = (0.3*(X["BMI"]-20)/40 + 0.2*X["HighBP"] + 0.2*X["Age"]/13
                + 0.15*X["HighChol"] + 0.1*X["GenHlth"]/5 + 0.05*np.random.rand(n))
        y = np.where(skor<0.25,0,np.where(skor<0.50,1,2))
        y[0],y[1],y[2] = 0,1,2

    agirliklar = compute_class_weight("balanced", classes=np.unique(y), y=y)
    sinif_ag   = {int(k): float(v) for k, v in zip(np.unique(y), agirliklar)}

    olcekleyici = StandardScaler()
    X_olcekli = olcekleyici.fit_transform(X)
    X_egitim, X_test, y_egitim, y_test = train_test_split(
        X_olcekli, y, test_size=0.2, random_state=42, stratify=y
    )
    pickle.dump(olcekleyici, open(OLC2_YOLU, "wb"))

    giris = keras.Input(shape=(X_egitim.shape[1],))
    x = layers.Dense(256, activation="relu")(giris)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(32, activation="relu")(x)
    cikis = layers.Dense(3, activation="softmax")(x)
    model = keras.Model(giris, cikis)
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    model.fit(
        X_egitim, y_egitim,
        epochs=50, batch_size=512,
        validation_split=0.15,
        class_weight=sinif_ag,
        callbacks=[
            callbacks.EarlyStopping(patience=8, restore_best_weights=True, verbose=0),
            callbacks.ReduceLROnPlateau(patience=4, factor=0.5, verbose=0)
        ],
        verbose=0
    )

    kayip, dogruluk = model.evaluate(X_test, y_test, verbose=0)
    print(f"  ✓ Model 2 tamamlandı — Test doğruluğu: %{dogruluk*100:.1f}")
    model.save(MODEL2_YOLU)
    return model, olcekleyici


# ── MODELLERİ YÜKLE VEYA EĞİT ───────────────────────────────────
print("=" * 55)
print("  Diyabet Çift Model Sistemi Başlatılıyor")
print("=" * 55)

if all(os.path.exists(f) for f in [MODEL1_YOLU, MODEL2_YOLU, OLC1_YOLU, OLC2_YOLU]):
    print("Kaydedilmiş modeller bulundu, yükleniyor...")
    import keras
    model1 = keras.models.load_model(MODEL1_YOLU)
    model2 = keras.models.load_model(MODEL2_YOLU)
    olc1   = pickle.load(open(OLC1_YOLU, "rb"))
    olc2   = pickle.load(open(OLC2_YOLU, "rb"))
    N1     = model1.input_shape[1]
    print("  ✓ Modeller yüklendi")
else:
    print("Modeller eğitiliyor (ilk çalıştırma)...\n")
    model1, olc1, N1 = model1_egit()
    model2, olc2 = model2_egit()
    print("\n✓ Her iki model başarıyla eğitildi!")


# ── BİRLEŞİK TAHMİN FONKSİYONU ──────────────────────────────────
def bmi_hesapla(boy, kilo):
    return round(kilo / (boy / 100) ** 2, 1)

def bmi_kat(bmi):
    if bmi < 18.5: return "Zayıf"
    elif bmi < 25: return "Normal ✓"
    elif bmi < 30: return "Fazla Kilolu ⚠️"
    elif bmi < 35: return "Obez (1. derece) ⚠️"
    else:          return "Obez (2. derece+) ⚠️"

def tahmin_yap(
    # Belirti soruları (Model 1)
    yas, cinsiyet,
    polyuri, polidipsi, kilo_kaybi, halsizlik,
    polyfaji, gorme_bulanik, kasinti, irritabilite,
    yara_iyilesmesi, kas_sertligi, sac_dokulme, obezite,
    # Yaşam tarzı soruları (Model 2)
    boy, kilo,
    yuksek_tansiyon, yuksek_kolesterol, kolesterol_kontrolu,
    sigara, inme, kalp_hastaligi,
    fiziksel_aktivite, meyve, sebze, agir_alkol,
    genel_saglik, mental_saglik, fiziksel_saglik,
    yurumezorlugu
):
    bmi = bmi_hesapla(boy, kilo)

    # — Model 1 tahmini (belirti) —
    girdi1 = np.array([[
        int(yas), int(cinsiyet == "Erkek"),
        int(polyuri), int(polidipsi), int(kilo_kaybi), int(halsizlik),
        int(polyfaji), 0,  # genital thrush yok
        int(gorme_bulanik), int(kasinti), int(irritabilite),
        int(yara_iyilesmesi), int(kas_sertligi), int(sac_dokulme),
        int(obezite or bmi >= 30), 0
    ]], dtype=float)
    # N1 özellik sayısına göre kes/doldur
    if girdi1.shape[1] < N1:
        girdi1 = np.hstack([girdi1, np.zeros((1, N1 - girdi1.shape[1]))])
    elif girdi1.shape[1] > N1:
        girdi1 = girdi1[:, :N1]

    girdi1_olc = olc1.transform(girdi1)
    prob1 = float(model1.predict(girdi1_olc, verbose=0)[0][0])
    # prob1: diyabet olasılığı (0–1)

    # — Model 2 tahmini (yaşam tarzı) —
    yas_kodu = min(max(int((int(yas) - 18) // 5) + 1, 1), 13)
    girdi2 = np.array([[
        int(yuksek_tansiyon), int(yuksek_kolesterol),
        int(kolesterol_kontrolu), float(bmi),
        int(sigara), int(inme), int(kalp_hastaligi),
        int(fiziksel_aktivite), int(meyve), int(sebze),
        int(agir_alkol),
        int(genel_saglik), int(mental_saglik), int(fiziksel_saglik),
        int(yurumezorlugu), int(cinsiyet == "Erkek"), yas_kodu
    ]], dtype=float)
    girdi2_olc = olc2.transform(girdi2)
    prob2 = model2.predict(girdi2_olc, verbose=0)[0]
    # prob2: [diyabet_yok, prediyabet, diyabet]

    # — Sonuçları birleştir —
    # Model 1: belirti skoru → diyabet olasılığı
    # Model 2: yaşam tarzı → 3 sınıf olasılığı
    # Ağırlıklı birleştirme: %50 belirti + %50 yaşam tarzı
    birlesik_diyabet  = 0.50 * prob1 + 0.50 * prob2[2]
    birlesik_pre      = 0.30 * (1 - prob1) * 0.5 + 0.50 * prob2[1]
    birlesik_normal   = 1 - birlesik_diyabet - birlesik_pre
    birlesik_normal   = max(0, birlesik_normal)

    toplam = birlesik_diyabet + birlesik_pre + birlesik_normal
    birlesik_diyabet /= toplam
    birlesik_pre     /= toplam
    birlesik_normal  /= toplam

    if birlesik_diyabet >= 0.45:
        tahmin_idx, tahmin = 2, "🔴 Diyabet Riski Yüksek"
    elif birlesik_diyabet >= 0.25 or birlesik_pre >= 0.35:
        tahmin_idx, tahmin = 1, "🟡 Prediyabet / Orta Risk"
    else:
        tahmin_idx, tahmin = 0, "🟢 Düşük Risk"

    # Risk faktörleri
    riskler = []
    if polyuri:          riskler.append("⚠️ Sık idrara çıkma (Poliüri)")
    if polidipsi:        riskler.append("⚠️ Aşırı susama / su tüketimi (Polidipsi)")
    if kilo_kaybi:       riskler.append("⚠️ Ani açıklanamayan kilo kaybı")
    if gorme_bulanik:    riskler.append("⚠️ Görme bulanıklığı")
    if halsizlik:        riskler.append("⚠️ Sürekli halsizlik / yorgunluk")
    if polyfaji:         riskler.append("⚠️ Aşırı iştah (Polifaji)")
    if yara_iyilesmesi:  riskler.append("⚠️ Yaraların geç iyileşmesi")
    if kas_sertligi:     riskler.append("⚠️ Kas sertliği")
    if kasinti:          riskler.append("⚠️ Cilt kaşıntısı")
    if irritabilite:     riskler.append("⚠️ Sinirlilik / irritabilite")
    if sac_dokulme:      riskler.append("⚠️ Saç dökülmesi")
    if bmi >= 30:        riskler.append(f"⚠️ BMI {bmi} — {bmi_kat(bmi)}")
    elif bmi >= 25:      riskler.append(f"⚠️ BMI {bmi} — {bmi_kat(bmi)}")
    if yuksek_tansiyon:  riskler.append("⚠️ Yüksek tansiyon")
    if yuksek_kolesterol:riskler.append("⚠️ Yüksek kolesterol")
    if kalp_hastaligi:   riskler.append("⚠️ Kalp hastalığı geçmişi")
    if int(yas) >= 45:   riskler.append("⚠️ 45+ yaş — diyabet riski artar")
    if sigara:           riskler.append("⚠️ Sigara kullanımı")
    if not fiziksel_aktivite: riskler.append("⚠️ Fiziksel aktivite yetersiz")

    # Koruyucu
    koruyucular = []
    if not polyuri and not polidipsi: koruyucular.append("✅ Temel diyabet belirtisi yok")
    if fiziksel_aktivite: koruyucular.append("✅ Düzenli fiziksel aktivite")
    if meyve and sebze:   koruyucular.append("✅ Dengeli beslenme")
    if not sigara:        koruyucular.append("✅ Sigara kullanmıyor")
    if bmi < 25:          koruyucular.append("✅ Sağlıklı kilo")
    if not agir_alkol:    koruyucular.append("✅ Alkol tüketimi normal")

    # Öneriler
    oneriler = []
    if tahmin_idx == 2:
        oneriler.append("🏥 ACİL: Endokrinoloji uzmanına başvurun.")
        oneriler.append("🩸 Açlık kan şekeri, HbA1c ve insülin testi yaptırın.")
        oneriler.append("📋 Diyabet tarama testi için doktorunuza gidin.")
    elif tahmin_idx == 1:
        oneriler.append("🏥 En kısa sürede bir doktora danışın.")
        oneriler.append("🩸 Kan şekeri takibine başlayın.")
    if bmi >= 25:
        oneriler.append(f"🥗 Hedef BMI: 18.5–24.9 (şu an: {bmi})")
    if not fiziksel_aktivite:
        oneriler.append("🚶 Haftada 150 dk orta yoğunluklu egzersiz yapın.")
    if polyuri or polidipsi:
        oneriler.append("💧 Sık idrara çıkma ve aşırı susama ciddi belirtilerdir, ihmal etmeyin.")
    if sigara:
        oneriler.append("🚭 Sigarayı bırakmak diyabet riskini önemli ölçüde düşürür.")
    if tahmin_idx == 0 and not riskler:
        oneriler.append("👍 Sağlıklı yaşam tarzınızı sürdürün!")

    return f"""## Tahmin Sonucu: {tahmin}

### 📊 Birleşik Model Olasılıkları
*(Belirti Modeli %50 + Yaşam Tarzı Modeli %50)*

🟢 Düşük Risk    : %{birlesik_normal*100:.1f}
🟡 Orta Risk     : %{birlesik_pre*100:.1f}
🔴 Yüksek Risk   : %{birlesik_diyabet*100:.1f}

### 🔬 Model Detayları
- Belirti modeli skoru   : %{prob1*100:.1f} diyabet riski
- Yaşam tarzı modeli     : %{prob2[2]*100:.1f} diyabet / %{prob2[1]*100:.1f} prediyabet

### 📏 Hesaplanan BMI
**{bmi}** — {bmi_kat(bmi)}  *(Boy: {boy} cm | Kilo: {kilo} kg)*

---

### ⚠️ Tespit Edilen Risk Faktörleri
{chr(10).join(riskler) if riskler else "Belirgin risk faktörü tespit edilmedi."}

### ✅ Koruyucu Faktörler
{chr(10).join(koruyucular) if koruyucular else "—"}

### 💡 Kişisel Öneriler
{chr(10).join(oneriler)}

---
*⚕️ Bu uygulama eğitim amaçlıdır. Tıbbi teşhis için lütfen bir doktora başvurun.*"""


# ── GRADIO ARAYÜZÜ ───────────────────────────────────────────
import gradio as gr

with gr.Blocks(title="Diyabet Risk Tahmini", theme=gr.themes.Soft(primary_hue="red")) as arayuz:

    gr.Markdown("""
    # 🩺 Diyabet Risk Tahmin Sistemi
    **Çift Model Mimarisi:** Belirti Analizi + Yaşam Tarzı Analizi
    > 📋 Adım 1'de klinik belirtilerinizi, Adım 2'de yaşam tarzınızı doldurun, ardından **Tahmin Et**'e basın.
    """)

    with gr.Tabs():

        # ── TAB 1: KLİNİK BELİRTİLER ────────────────────────────
        with gr.Tab("🔬 Adım 1 — Klinik Belirtiler"):
            gr.Markdown("### Yaşadığınız belirtileri işaretleyin")
            with gr.Row():
                with gr.Column():
                    yas      = gr.Slider(18, 80, value=35, step=1, label="Yaşınız")
                    cinsiyet = gr.Radio(choices=["Kadın", "Erkek"], value="Kadın", label="Cinsiyet")

                    gr.Markdown("#### 💧 İdrar & Susama")
                    polyuri   = gr.Checkbox(label="Sık idrara çıkma (Poliüri)", value=False)
                    polidipsi = gr.Checkbox(label="Aşırı susama / sürekli su içme ihtiyacı (Polidipsi)", value=False)

                    gr.Markdown("#### ⚖️ Kilo & Enerji")
                    kilo_kaybi = gr.Checkbox(label="Ani açıklanamayan kilo kaybı", value=False)
                    halsizlik  = gr.Checkbox(label="Sürekli halsizlik / yorgunluk", value=False)
                    polyfaji   = gr.Checkbox(label="Aşırı iştah — sürekli acıkma (Polifaji)", value=False)
                    obezite    = gr.Checkbox(label="Aşırı kilolu / obez olduğunuzu düşünüyor musunuz?", value=False)

                with gr.Column():
                    gr.Markdown("#### 👁️ Görme & Cilt")
                    gorme_bulanik = gr.Checkbox(label="Görme bulanıklığı", value=False)
                    kasinti       = gr.Checkbox(label="Açıklanamayan cilt kaşıntısı", value=False)
                    sac_dokulme   = gr.Checkbox(label="Saç dökülmesi", value=False)

                    gr.Markdown("#### 🦵 Sinir & Kas")
                    kas_sertligi = gr.Checkbox(label="Kas sertliği / kramp", value=False)
                    irritabilite = gr.Checkbox(label="Sinirlilik / irritabilite artışı", value=False)

                    gr.Markdown("#### 🩹 İyileşme")
                    yara_iyilesmesi = gr.Checkbox(label="Yaraların geç iyileşmesi", value=False)

        # ── TAB 2: YAŞAM TARZI + BUTON + SONUÇ ──────────────────
        with gr.Tab("🏃 Adım 2 — Yaşam Tarzı & Tahmin"):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### 📏 Boy & Kilo")
                    boy  = gr.Slider(100, 220, value=170, step=1, label="Boy (cm)")
                    kilo = gr.Slider(30, 200, value=75,  step=1, label="Kilo (kg)")

                    gr.Markdown("### 🫀 Klinik Bilgiler")
                    yuksek_tansiyon     = gr.Checkbox(label="Yüksek tansiyon var mı?", value=False)
                    yuksek_kolesterol   = gr.Checkbox(label="Yüksek kolesterol var mı?", value=False)
                    kolesterol_kontrolu = gr.Checkbox(label="Son 5 yılda kolesterol testi yaptırdınız mı?", value=True)
                    kalp_hastaligi      = gr.Checkbox(label="Kalp hastalığı veya kalp krizi geçirdiniz mi?", value=False)
                    inme                = gr.Checkbox(label="İnme (felç) geçirdiniz mi?", value=False)
                    yurumezorlugu       = gr.Checkbox(label="Yürümekte zorluk çekiyor musunuz?", value=False)

                with gr.Column():
                    gr.Markdown("### 🏃 Yaşam Tarzı")
                    fiziksel_aktivite = gr.Checkbox(label="Düzenli egzersiz yapıyor musunuz?", value=True)
                    meyve             = gr.Checkbox(label="Her gün meyve tüketiyor musunuz?", value=True)
                    sebze             = gr.Checkbox(label="Her gün sebze tüketiyor musunuz?", value=True)
                    sigara            = gr.Checkbox(label="Sigara kullanıyor musunuz?", value=False)
                    agir_alkol        = gr.Checkbox(label="Ağır alkol tüketimi var mı?", value=False)

                    gr.Markdown("### 😓 Sağlık Durumu")
                    genel_saglik    = gr.Slider(1, 5, value=2, step=1,
                                                label="Genel sağlık durumunuz (1=Mükemmel, 5=Çok Kötü)")
                    mental_saglik   = gr.Slider(0, 30, value=2, step=1,
                                                label="Son 30 günde ruhsal sağlık sorunu yaşadığınız gün sayısı")
                    fiziksel_saglik = gr.Slider(0, 30, value=3, step=1,
                                                label="Son 30 günde fiziksel sağlık sorunu yaşadığınız gün sayısı")

            # Buton ve sonuç — sadece Adım 2 sekmesinin altında
            with gr.Row():
                temizle_btn = gr.Button("🗑️ Temizle", scale=1, variant="secondary")
                tahmin_btn  = gr.Button("🔍 Tahmin Et", variant="primary", scale=3)

            sonuc = gr.Markdown()

    # Tüm bileşenler
    belirti_bilesenler = [
        yas, cinsiyet,
        polyuri, polidipsi, kilo_kaybi, halsizlik,
        polyfaji, gorme_bulanik, kasinti, irritabilite,
        yara_iyilesmesi, kas_sertligi, sac_dokulme, obezite
    ]
    yasam_bilesenler = [
        boy, kilo,
        yuksek_tansiyon, yuksek_kolesterol, kolesterol_kontrolu,
        sigara, inme, kalp_hastaligi,
        fiziksel_aktivite, meyve, sebze, agir_alkol,
        genel_saglik, mental_saglik, fiziksel_saglik, yurumezorlugu
    ]
    tum_bilesenler = belirti_bilesenler + yasam_bilesenler

    # Temizle
    temizle_btn.click(
        fn=lambda: (
            35, "Kadın",
            False, False, False, False, False, False,
            False, False, False, False, False, False,
            170, 75,
            False, False, True, False, False, False,
            True, True, True, False,
            2, 2, 3, False
        ),
        inputs=[],
        outputs=tum_bilesenler
    )

    # Tahmin
    tahmin_btn.click(
        fn=tahmin_yap,
        inputs=tum_bilesenler,
        outputs=sonuc
    )

    gr.Markdown("> ⚕️ *Bu uygulama eğitim amaçlıdır. Tıbbi teşhis için lütfen bir doktora başvurun.*")



# ═══════════════════════════════════════════════════════════════════
#  VERİ ANALİZİ MODÜLÜ — Diyabet Veri Bilimi Dersi
#  Çalıştırmak için: python diyabet_combo.py --analiz
# ═══════════════════════════════════════════════════════════════════

def veri_analizi_calistir():
    """
    Diyabet veri setleri üzerinde kapsamlı veri analizi.
    Teknikler:
      1. Betimsel İstatistik
      2. Korelasyon Analizi
      3. Özellik Önemi (Feature Importance)
      4. Sınıf Dağılımı (Class Distribution)
      5. Risk Faktörü Etkisi (Belirti Bazlı)
      6. Yaşam Tarzı Risk Profili
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import seaborn as sns
    from sklearn.preprocessing import LabelEncoder
    from sklearn.ensemble import RandomForestClassifier

    sns.set_theme(style="whitegrid", palette="muted")
    CIKTI_KLASORU = "analiz_ciktilari"
    os.makedirs(CIKTI_KLASORU, exist_ok=True)

    print("\n" + "═" * 60)
    print("  VERİ ANALİZİ BAŞLIYOR")
    print("═" * 60)

    # ── VERİ YÜKLEMESİ ─────────────────────────────────────────
    print("\n[1/6] Veri setleri yükleniyor...")

    try:
        from ucimlrepo import fetch_ucirepo
        ds1 = fetch_ucirepo(id=529)
        X1_ham = ds1.data.features.copy()
        y1_ham = ds1.data.targets.values.ravel()
        for s in X1_ham.columns:
            X1_ham[s] = LabelEncoder().fit_transform(X1_ham[s].astype(str))
        le = LabelEncoder()
        y1 = le.fit_transform(y1_ham.astype(str))
        df_belirti = X1_ham.copy()
        df_belirti["Diyabet"] = y1
        print(f"  ✓ Belirti veri seti: {df_belirti.shape[0]} kayıt, {df_belirti.shape[1]-1} özellik")

        ds2 = fetch_ucirepo(id=891)
        X2_ham = ds2.data.features
        y2 = ds2.data.targets.values.ravel().astype(int)
        sutunlar2 = [
            "HighBP","HighChol","CholCheck","BMI","Smoker","Stroke",
            "HeartDiseaseorAttack","PhysActivity","Fruits","Veggies",
            "HvyAlcoholConsump","GenHlth","MentHlth","PhysHlth",
            "DiffWalk","Sex","Age"
        ]
        df_yasam = X2_ham[sutunlar2].copy()
        df_yasam["Diyabet"] = y2
        print(f"  ✓ Yaşam tarzı veri seti: {df_yasam.shape[0]:,} kayıt, {df_yasam.shape[1]-1} özellik")
        gercek_veri = True
    except Exception:
        print("  ℹ Gerçek veri çekilemedi — sentetik veri ile analiz yapılıyor")
        gercek_veri = False

        # Sentetik Belirti Verisi
        n = 520
        np.random.seed(42)
        df_belirti = pd.DataFrame({
            "Age": np.random.randint(20, 65, n),
            "Gender": np.random.randint(0, 2, n),
            "Polyuria": np.random.binomial(1, 0.55, n),
            "Polydipsia": np.random.binomial(1, 0.60, n),
            "sudden_weight_loss": np.random.binomial(1, 0.45, n),
            "weakness": np.random.binomial(1, 0.50, n),
            "Polyphagia": np.random.binomial(1, 0.40, n),
            "Genital_thrush": np.random.binomial(1, 0.25, n),
            "visual_blurring": np.random.binomial(1, 0.35, n),
            "Itching": np.random.binomial(1, 0.40, n),
            "Irritability": np.random.binomial(1, 0.30, n),
            "delayed_healing": np.random.binomial(1, 0.35, n),
            "partial_paresis": np.random.binomial(1, 0.30, n),
            "muscle_stiffness": np.random.binomial(1, 0.28, n),
            "Alopecia": np.random.binomial(1, 0.22, n),
            "Obesity": np.random.binomial(1, 0.35, n),
        })
        skor = (
            0.25 * df_belirti["Polyuria"] + 0.20 * df_belirti["Polydipsia"] +
            0.15 * df_belirti["sudden_weight_loss"] + 0.15 * df_belirti["weakness"] +
            0.10 * df_belirti["Polyphagia"] + 0.15 * np.random.rand(n)
        )
        df_belirti["Diyabet"] = (skor > 0.4).astype(int)

        # Sentetik Yaşam Tarzı Verisi
        n2 = 50000
        np.random.seed(0)
        df_yasam = pd.DataFrame({
            "HighBP": np.random.binomial(1, .43, n2),
            "HighChol": np.random.binomial(1, .42, n2),
            "CholCheck": np.random.binomial(1, .96, n2),
            "BMI": np.random.normal(28.4, 6.5, n2).clip(10, 80),
            "Smoker": np.random.binomial(1, .44, n2),
            "Stroke": np.random.binomial(1, .04, n2),
            "HeartDiseaseorAttack": np.random.binomial(1, .09, n2),
            "PhysActivity": np.random.binomial(1, .75, n2),
            "Fruits": np.random.binomial(1, .63, n2),
            "Veggies": np.random.binomial(1, .81, n2),
            "HvyAlcoholConsump": np.random.binomial(1, .06, n2),
            "GenHlth": np.random.randint(1, 6, n2),
            "MentHlth": np.random.poisson(3.2, n2).clip(0, 30),
            "PhysHlth": np.random.poisson(4.8, n2).clip(0, 30),
            "DiffWalk": np.random.binomial(1, .17, n2),
            "Sex": np.random.binomial(1, .44, n2),
            "Age": np.random.randint(1, 14, n2),
        })
        skor2 = (
            0.3 * (df_yasam["BMI"] - 20) / 40 + 0.2 * df_yasam["HighBP"] +
            0.2 * df_yasam["Age"] / 13 + 0.15 * df_yasam["HighChol"] +
            0.1 * df_yasam["GenHlth"] / 5 + 0.05 * np.random.rand(n2)
        )
        df_yasam["Diyabet"] = np.where(skor2 < 0.25, 0, np.where(skor2 < 0.50, 1, 2))

    # ── ANALİZ 1: BETİMSEL İSTATİSTİK ─────────────────────────
    print("\n[2/6] Betimsel istatistikler hesaplanıyor...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Betimsel İstatistik — Sınıf Dağılımı", fontsize=14, fontweight="bold")

    # Belirti veri seti sınıf dağılımı
    sinif_sayilari1 = pd.Series(y1 if gercek_veri else df_belirti["Diyabet"]).value_counts().sort_index()
    etiketler1 = ["Diyabet Yok", "Diyabet Var"]
    renkler1 = ["#4CAF50", "#F44336"]
    bars1 = axes[0].bar(etiketler1, sinif_sayilari1.values, color=renkler1, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars1, sinif_sayilari1.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                     f"{val}\n(%{val/sinif_sayilari1.sum()*100:.1f})",
                     ha="center", va="bottom", fontweight="bold", fontsize=11)
    axes[0].set_title("Belirti Veri Seti — Sınıf Dağılımı\n(UCI #529, 520 kayıt)", fontsize=11)
    axes[0].set_ylabel("Kayıt Sayısı")
    axes[0].set_ylim(0, sinif_sayilari1.max() * 1.2)

    # Yaşam tarzı veri seti sınıf dağılımı
    sinif_sayilari2 = df_yasam["Diyabet"].value_counts().sort_index()
    etiketler2 = ["Diyabet Yok", "Prediyabet", "Diyabet"]
    renkler2 = ["#4CAF50", "#FFC107", "#F44336"]
    bars2 = axes[1].bar(etiketler2, sinif_sayilari2.values, color=renkler2, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars2, sinif_sayilari2.values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + sinif_sayilari2.max() * 0.01,
                     f"{val:,}\n(%{val/sinif_sayilari2.sum()*100:.1f})",
                     ha="center", va="bottom", fontweight="bold", fontsize=10)
    axes[1].set_title("Yaşam Tarzı Veri Seti — Sınıf Dağılımı\n(CDC #891)", fontsize=11)
    axes[1].set_ylabel("Kayıt Sayısı")
    axes[1].set_ylim(0, sinif_sayilari2.max() * 1.2)

    plt.tight_layout()
    plt.savefig(f"{CIKTI_KLASORU}/1_sinif_dagilimi.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ Sınıf dağılımı grafiği kaydedildi.")

    # Betimsel istatistik özeti
    ozet = df_belirti.describe().round(2)
    print("\n  Belirti Veri Seti — Betimsel İstatistik:")
    print(ozet.to_string())

    # ── Türkçe sütun adı haritaları ────────────────────────────
    BELIRTI_TR = {
        "Age": "Yaş", "Gender": "Cinsiyet",
        "Polyuria": "Sık İdrara Çıkma", "Polydipsia": "Aşırı Susama",
        "sudden_weight_loss": "Ani Kilo Kaybı", "weakness": "Halsizlik",
        "Polyphagia": "Aşırı İştah", "Genital_thrush": "Genital Mantar",
        "visual_blurring": "Görme Bulanıklığı", "Itching": "Cilt Kaşıntısı",
        "Irritability": "Sinirlilik", "delayed_healing": "Yara Geç İyileşmesi",
        "partial_paresis": "Kısmi Felç", "muscle_stiffness": "Kas Sertliği",
        "Alopecia": "Saç Dökülmesi", "Obesity": "Obezite",
        "Diyabet": "Diyabet",
    }
    YASAM_TR = {
        "HighBP": "Yüksek Tansiyon", "HighChol": "Yüksek Kolesterol",
        "CholCheck": "Kolesterol Testi", "BMI": "Vücut Kitle İndeksi",
        "Smoker": "Sigara", "Stroke": "İnme (Felç)",
        "HeartDiseaseorAttack": "Kalp Hastalığı", "PhysActivity": "Fiziksel Aktivite",
        "Fruits": "Meyve Tüketimi", "Veggies": "Sebze Tüketimi",
        "HvyAlcoholConsump": "Ağır Alkol", "GenHlth": "Genel Sağlık",
        "MentHlth": "Ruhsal Sağlık", "PhysHlth": "Fiziksel Sağlık",
        "DiffWalk": "Yürüme Güçlüğü", "Sex": "Cinsiyet", "Age": "Yaş",
        "Diyabet": "Diyabet",
    }

    # ── ANALİZ 2: KORELASYON ANALİZİ ──────────────────────────
    print("\n[3/6] Korelasyon analizi yapılıyor...")

    # Sütunları Türkçeye çevir
    df_belirti_tr = df_belirti.rename(columns=BELIRTI_TR)

    fig, ax = plt.subplots(figsize=(12, 9))
    korelasyon = df_belirti_tr.corr()
    mask = np.triu(np.ones_like(korelasyon, dtype=bool))
    sns.heatmap(
        korelasyon, mask=mask, annot=True, fmt=".2f",
        cmap="RdYlGn", center=0, linewidths=0.5,
        ax=ax, annot_kws={"size": 8}
    )
    ax.set_title("Özellikler Arası Korelasyon Matrisi\n(Belirti Veri Seti)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{CIKTI_KLASORU}/2_korelasyon_matrisi.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Diyabetle en yüksek korelasyonlu özellikler
    diyabet_korelasyon = korelasyon["Diyabet"].drop("Diyabet").sort_values(ascending=False)
    print("\n  Diyabetle en yüksek korelasyonlu 5 özellik:")
    for ozellik, kor in diyabet_korelasyon.head(5).items():
        print(f"    {ozellik:30s}: {kor:+.3f}")
    print("  ✓ Korelasyon matrisi grafiği kaydedildi.")

    # ── ANALİZ 3: ÖZELLİK ÖNEMİ ───────────────────────────────
    print("\n[4/6] Özellik önemi hesaplanıyor (Random Forest)...")

    # Belirti veri seti için
    X_b = df_belirti.drop("Diyabet", axis=1)
    y_b = df_belirti["Diyabet"]
    rf1 = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf1.fit(X_b, y_b)
    # İndex'i Türkçe isimlerle oluştur
    onem1_idx = [BELIRTI_TR.get(c, c) for c in X_b.columns]
    onem1 = pd.Series(rf1.feature_importances_, index=onem1_idx).sort_values(ascending=True)

    # Yaşam tarzı veri seti için (örneklem al — büyük veri)
    idx_orneklem = np.random.choice(len(df_yasam), size=min(20000, len(df_yasam)), replace=False)
    X_y_orneklem = df_yasam.drop("Diyabet", axis=1).iloc[idx_orneklem]
    y_y_orneklem = df_yasam["Diyabet"].iloc[idx_orneklem]
    rf2 = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf2.fit(X_y_orneklem, y_y_orneklem)
    # İndex'i Türkçe isimlerle oluştur
    onem2_idx = [YASAM_TR.get(c, c) for c in X_y_orneklem.columns]
    onem2 = pd.Series(rf2.feature_importances_, index=onem2_idx).sort_values(ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("Özellik Önemi — Random Forest\n(Her belirti/faktör diyabeti ne kadar etkiliyor?)",
                 fontsize=13, fontweight="bold")

    # Belirti modeli özellik önemi
    renkler_b = ["#F44336" if v > onem1.median() else "#90CAF9" for v in onem1.values]
    bars = axes[0].barh(onem1.index, onem1.values, color=renkler_b, edgecolor="white")
    axes[0].set_title("Belirti Veri Seti (UCI #529)", fontsize=11)
    axes[0].set_xlabel("Önem Skoru")
    for bar, val in zip(bars, onem1.values):
        axes[0].text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                     f"{val:.3f}", va="center", fontsize=8)
    kirmizi = mpatches.Patch(color="#F44336", label="Orta üstü önem")
    mavi = mpatches.Patch(color="#90CAF9", label="Orta altı önem")
    axes[0].legend(handles=[kirmizi, mavi], loc="lower right", fontsize=8)

    # Yaşam tarzı modeli özellik önemi
    renkler_y = ["#F44336" if v > onem2.median() else "#90CAF9" for v in onem2.values]
    bars2 = axes[1].barh(onem2.index, onem2.values, color=renkler_y, edgecolor="white")
    axes[1].set_title("Yaşam Tarzı Veri Seti (CDC #891)", fontsize=11)
    axes[1].set_xlabel("Önem Skoru")
    for bar, val in zip(bars2, onem2.values):
        axes[1].text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                     f"{val:.3f}", va="center", fontsize=8)
    axes[1].legend(handles=[kirmizi, mavi], loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig(f"{CIKTI_KLASORU}/3_ozellik_onemi.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n  En önemli 3 belirti:")
    for ozellik, skor in onem1.sort_values(ascending=False).head(3).items():
        print(f"    {ozellik:30s}: {skor:.4f}")
    print(f"\n  En önemli 3 yaşam tarzı faktörü:")
    for ozellik, skor in onem2.sort_values(ascending=False).head(3).items():
        print(f"    {ozellik:30s}: {skor:.4f}")
    print("  ✓ Özellik önemi grafiği kaydedildi.")

    # ── ANALİZ 4: BELİRTİ BAZLI DİYABET ETKİSİ ────────────────
    print("\n[5/6] Belirti bazlı diyabet oranları hesaplanıyor...")

    belirti_sutunlari = [
        "Polyuria", "Polydipsia", "sudden_weight_loss", "weakness",
        "Polyphagia", "Genital_thrush", "visual_blurring", "Itching",
        "Irritability", "delayed_healing", "partial_paresis",
        "muscle_stiffness", "Alopecia", "Obesity"
    ]
    belirti_adlari = {
        "Polyuria": "Sık İdrara Çıkma",
        "Polydipsia": "Aşırı Susama",
        "sudden_weight_loss": "Ani Kilo Kaybı",
        "weakness": "Halsizlik",
        "Polyphagia": "Aşırı İştah",
        "Genital_thrush": "Genital Mantar",
        "visual_blurring": "Görme Bulanıklığı",
        "Itching": "Cilt Kaşıntısı",
        "Irritability": "Sinirlilik",
        "delayed_healing": "Yara Geç İyileşmesi",
        "partial_paresis": "Kısmi Felç",
        "muscle_stiffness": "Kas Sertliği",
        "Alopecia": "Saç Dökülmesi",
        "Obesity": "Obezite",
    }

    mevcut_belirti = [s for s in belirti_sutunlari if s in df_belirti.columns]
    oranlar = {}
    for s in mevcut_belirti:
        var_grup = df_belirti[df_belirti[s] == 1]["Diyabet"].mean()
        yok_grup = df_belirti[df_belirti[s] == 0]["Diyabet"].mean()
        oranlar[belirti_adlari.get(s, s)] = {"Belirti Var": var_grup * 100, "Belirti Yok": yok_grup * 100}

    df_oranlar = pd.DataFrame(oranlar).T
    df_oranlar["Fark"] = df_oranlar["Belirti Var"] - df_oranlar["Belirti Yok"]
    df_oranlar = df_oranlar.sort_values("Fark", ascending=True)

    fig, ax = plt.subplots(figsize=(12, 8))
    x = np.arange(len(df_oranlar))
    genislik = 0.35
    b1 = ax.barh(x - genislik / 2, df_oranlar["Belirti Yok"], genislik,
                  label="Belirti Yok", color="#4CAF50", alpha=0.85)
    b2 = ax.barh(x + genislik / 2, df_oranlar["Belirti Var"], genislik,
                  label="Belirti Var", color="#F44336", alpha=0.85)
    ax.set_yticks(x)
    ax.set_yticklabels(df_oranlar.index, fontsize=10)
    ax.set_xlabel("Diyabet Görülme Oranı (%)", fontsize=11)
    ax.set_title("Her Belirti İçin Diyabet Görülme Oranı\n(Belirtiyi Taşıyanlar vs Taşımayanlar)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.axvline(x=50, color="gray", linestyle="--", alpha=0.5, label="%50 çizgisi")

    for bar in b1:
        w = bar.get_width()
        ax.text(w + 0.5, bar.get_y() + bar.get_height() / 2,
                f"%{w:.0f}", va="center", fontsize=8, color="#2E7D32")
    for bar in b2:
        w = bar.get_width()
        ax.text(w + 0.5, bar.get_y() + bar.get_height() / 2,
                f"%{w:.0f}", va="center", fontsize=8, color="#C62828")

    plt.tight_layout()
    plt.savefig(f"{CIKTI_KLASORU}/4_belirti_diyabet_etkisi.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ Belirti-diyabet etkisi grafiği kaydedildi.")

    # ── ANALİZ 5: BMI & YAŞ RİSK PROFİLİ ──────────────────────
    print("\n[6/6] BMI ve yaş risk profili çiziliyor...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Yaşam Tarzı Risk Profili", fontsize=13, fontweight="bold")

    # BMI dağılımı — sınıf bazlı
    renk_map = {0: "#4CAF50", 1: "#FFC107", 2: "#F44336"}
    etiket_map = {0: "Diyabet Yok", 1: "Prediyabet", 2: "Diyabet"}
    for sinif in sorted(df_yasam["Diyabet"].unique()):
        alt_set = df_yasam[df_yasam["Diyabet"] == sinif]["BMI"]
        axes[0].hist(alt_set.sample(min(3000, len(alt_set)), random_state=42),
                     bins=40, alpha=0.6, label=etiket_map[sinif],
                     color=renk_map[sinif], edgecolor="none")
    axes[0].set_xlabel("BMI")
    axes[0].set_ylabel("Kişi Sayısı")
    axes[0].set_title("BMI Dağılımı — Sınıf Bazlı")
    axes[0].legend()
    axes[0].axvline(x=25, color="orange", linestyle="--", alpha=0.7, label="Fazla kilolu sınırı")
    axes[0].axvline(x=30, color="red", linestyle="--", alpha=0.7, label="Obezite sınırı")

    # Yaş grubu bazlı diyabet oranı
    df_yas_grup = df_yasam.copy()
    yas_etiketleri = {
        1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44",
        6: "45-49", 7: "50-54", 8: "55-59", 9: "60-64", 10: "65-69",
        11: "70-74", 12: "75-79", 13: "80+"
    }
    df_yas_grup["YasGrubu"] = df_yas_grup["Age"].map(yas_etiketleri)
    diyabet_yas = df_yas_grup[df_yas_grup["Diyabet"] == 2].groupby("Age").size()
    toplam_yas = df_yas_grup.groupby("Age").size()
    oran_yas = (diyabet_yas / toplam_yas * 100).fillna(0)

    etiketler_yas = [yas_etiketleri.get(i, str(i)) for i in oran_yas.index]
    renkler_yas = plt.cm.RdYlGn_r(np.linspace(0.2, 0.9, len(oran_yas)))
    axes[1].bar(etiketler_yas, oran_yas.values, color=renkler_yas, edgecolor="white")
    axes[1].set_xlabel("Yaş Grubu")
    axes[1].set_ylabel("Diyabet Oranı (%)")
    axes[1].set_title("Yaş Grubuna Göre Diyabet Görülme Oranı")
    axes[1].tick_params(axis="x", rotation=45)
    for i, val in enumerate(oran_yas.values):
        axes[1].text(i, val + 0.3, f"%{val:.1f}", ha="center", fontsize=7, fontweight="bold")

    plt.tight_layout()
    plt.savefig(f"{CIKTI_KLASORU}/5_bmi_yas_profili.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ BMI & yaş profili grafiği kaydedildi.")

    # ── ÖZET RAPOR ─────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  ANALİZ TAMAMLANDI")
    print("═" * 60)
    print(f"\n  Çıktılar '{CIKTI_KLASORU}/' klasörüne kaydedildi:")
    print("    1_sinif_dagilimi.png     — Sınıf dağılımı")
    print("    2_korelasyon_matrisi.png — Özellikler arası korelasyon")
    print("    3_ozellik_onemi.png      — Her belirtinin/faktörün önemi")
    print("    4_belirti_diyabet_etkisi.png — Hangi belirti diyabeti ne kadar etkiliyor")
    print("    5_bmi_yas_profili.png    — BMI ve yaş risk profili")
    print()


# ── KOMUT SATIRI ARGÜMANI ─────────────────────────────────────────
import sys
if __name__ == "__main__" and "--analiz" in sys.argv:
    veri_analizi_calistir()
elif __name__ == "__main__":
    print("\n  💡 İpucu: Veri analizini çalıştırmak için:")
    print("     python diyabet_combo.py --analiz\n")
    print("  Uygulama başlatılıyor → http://localhost:7860\n")
    arayuz.launch(server_name="localhost", server_port=7860, inbrowser=True)
