# 🩺 Diyabet Risk Tahmini — Çift Model Derin Öğrenme Sistemi

Kişinin **klinik belirtileri** ve **yaşam tarzı** bilgilerinden diyabet riskini tahmin eden, iki ayrı derin sinir ağını birleştiren (ensemble) ve sonucu **Gradio web arayüzü** üzerinden sunan uçtan uca bir veri bilimi projesi.

> ⚕️ Bu uygulama eğitim amaçlıdır. Tıbbi teşhis için lütfen bir doktora başvurun.

---

## 📌 Proje Hakkında

Diyabet; pankreasın yeterli insülin üretememesi ya da vücudun insülini etkin kullanamaması sonucu kan şekerinin kronik olarak yüksek seyrettiği metabolik bir hastalıktır. Bu projede iki farklı veri seti üzerinde bağımsız iki model eğitilmiş ve çıktıları birleştirilerek yorumlanabilir bir **risk skoru** üretilmiştir:

| | Model 1 — Belirti Modeli | Model 2 — Yaşam Tarzı Modeli |
|---|---|---|
| **Veri seti** | UCI Early Stage Diabetes Risk Prediction (#529) | CDC Diabetes Health Indicators (UCI #891, BRFSS) |
| **Kayıt sayısı** | 520 | 253.680 |
| **Özellik** | 16 klinik belirti | 17 yaşam tarzı / sağlık göstergesi |
| **Hedef** | Diyabet var / yok | Diyabet yok / Prediyabet / Diyabet |

Nihai risk skoru iki modelin çıktısının birleşimiyle (%50 belirti + %50 yaşam tarzı) hesaplanır ve kullanıcıya **Düşük / Orta / Yüksek** risk olarak, risk faktörleri ve öneriler ile birlikte gösterilir.

---

## ✨ Özellikler

- 🔬 **Adım 1 — Klinik Belirtiler:** Sık idrara çıkma, aşırı susama, ani kilo kaybı, halsizlik, görme bulanıklığı gibi belirtilerin girilmesi
- 🏃 **Adım 2 — Yaşam Tarzı:** Boy/kilo (otomatik BMI hesabı), tansiyon, kolesterol, egzersiz, beslenme, sigara/alkol ve genel sağlık durumu
- 📊 Risk skoru, tespit edilen risk faktörleri, koruyucu faktörler ve kişiye özel öneriler
- 💾 Eğitilmiş modeller ve ölçekleyiciler kaydedildiği için her çalıştırmada yeniden eğitim gerekmez
- 📈 Ayrı bir **veri analizi modu** ile grafik çıktıları üretme

---

## 📊 Veri Analizi

Veri analizi aşamasında betimsel istatistik, korelasyon analizi (Pearson), Random Forest ile özellik önemi, belirti etkisi ve BMI/yaş risk profili incelenmiştir.

| Sınıf Dağılımı | Korelasyon Matrisi |
|---|---|
| ![Sınıf dağılımı](analiz_ciktilari/1_sinif_dagilimi.png) | ![Korelasyon matrisi](analiz_ciktilari/2_korelasyon_matrisi.png) |

| Özellik Önemi (Random Forest) | Belirtilerin Diyabete Etkisi |
|---|---|
| ![Özellik önemi](analiz_ciktilari/3_ozellik_onemi.png) | ![Belirti etkisi](analiz_ciktilari/4_belirti_diyabet_etkisi.png) |

**BMI ve Yaş Risk Profili**

![BMI ve yaş profili](analiz_ciktilari/5_bmi_yas_profili.png)

---

## 🧠 Model Mimarileri

| Katman | Model 1 (Belirti) | Model 2 (Yaşam Tarzı) |
|---|---|---|
| Giriş | 16 özellik | 17 özellik |
| Gizli Katman 1 | Dense(128, ReLU) + BatchNorm + Dropout(0.3) | Dense(256, ReLU) + BatchNorm + Dropout(0.4) |
| Gizli Katman 2 | Dense(64, ReLU) + BatchNorm + Dropout(0.2) | Dense(128, ReLU) + BatchNorm + Dropout(0.3) |
| Gizli Katman 3 | Dense(32, ReLU) | Dense(64, ReLU) + Dropout(0.2) |
| Gizli Katman 4 | — | Dense(32, ReLU) |
| Çıkış | Dense(1, Sigmoid) | Dense(3, Softmax) |
| Kayıp fonksiyonu | Binary Crossentropy | Sparse Categorical Crossentropy |
| Batch size | 16 | 512 |

**Kullanılan teknikler:**
- **Veri ön işleme:** LabelEncoder ile kategorik verilerin sayısallaştırılması, StandardScaler ile ölçekleme (ölçekleyiciler tahmin sırasında da kullanılmak üzere `.pkl` olarak kaydedilir)
- **Dengesiz veri:** `class_weight='balanced'` ile azınlık sınıfın daha ağır cezalandırılması
- **EarlyStopping:** Doğrulama kaybı 10 tur iyileşmezse eğitim durur, en iyi ağırlıklar geri yüklenir
- **ReduceLROnPlateau:** 5 tur durağanlıkta öğrenme hızı yarıya indirilir
- **Optimizer:** Adam

---

## 📁 Dosya Yapısı

```
Diyabet-Risk-Tahmini/
├── diyabet_combo.py        # Ana program: model eğitimi, tahmin, Gradio arayüzü ve veri analizi
├── model_belirti.keras     # Eğitilmiş belirti modeli (Model 1)
├── model_yasam.keras       # Eğitilmiş yaşam tarzı modeli (Model 2)
├── olc_belirti.pkl         # Model 1 için StandardScaler
├── olc_yasam.pkl           # Model 2 için StandardScaler
└── analiz_ciktilari/       # Veri analizi grafikleri (5 adet .png)
```

---

## 🛠️ Kullanılan Teknolojiler

- Python
- TensorFlow / Keras
- scikit-learn
- pandas, NumPy
- Matplotlib, Seaborn
- Gradio
- ucimlrepo (veri setlerini UCI'dan indirmek için)

---

## 🚀 Kurulum ve Çalıştırma

> **Gereksinim:** Python 3.10 – 3.12 (TensorFlow uyumluluğu için önerilir). Modeller Keras 3 ile kaydedilmiştir.

**1. Projeyi indirin**

Bu sayfadaki yeşil **Code** butonu → **Download ZIP** ile indirip klasörü çıkarın, ya da:
```bash
git clone https://github.com/Sudeenurrr/Diyabet-Risk-Tahmini.git
```

**2. Terminali proje klasöründe açın**
```bash
cd Diyabet-Risk-Tahmini
```
> Program model dosyalarını (`.keras`, `.pkl`) bulunduğu klasörden okuduğu için komutlar **proje klasörünün içinden** çalıştırılmalıdır.

**3. Gerekli paketleri kurun**
```bash
pip install tensorflow keras scikit-learn gradio numpy pandas matplotlib seaborn ucimlrepo
```

**4. Uygulamayı başlatın**
```bash
python diyabet_combo.py
```
- Kayıtlı modeller (`model_belirti.keras`, `model_yasam.keras`, `olc_belirti.pkl`, `olc_yasam.pkl`) klasörde bulunduğu için **yeniden eğitim yapılmaz**, modeller doğrudan yüklenir.
- Arayüz tarayıcıda otomatik olarak **http://localhost:7860** adresinde açılır.
- Model dosyaları silinirse program ilk çalıştırmada veri setlerini UCI'dan indirip modelleri **yeniden eğitir** (internet bağlantısı gerekir).

**5. (İsteğe bağlı) Veri analizini çalıştırın**
```bash
python diyabet_combo.py --analiz
```
Veri setleri UCI'dan indirilir (internet gerekir) ve 5 grafik `analiz_ciktilari/` klasörüne kaydedilir.
