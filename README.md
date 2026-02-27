# Türkçe Haber Sınıflandırma (Turkish News Classification) 📰🤖

Bu proje, Doğal Dil İşleme (NLP) teknikleri ve makine öğrenmesi algoritmaları kullanılarak Türkçe haber metinlerini **Sağlık** ve **Teknoloji** kategorilerine otomatik olarak sınıflandırmayı amaçlamaktadır. 

## 📌 Proje Özeti
Kullanılan veri seti, KEMİK Doğal Dil İşleme Grubu'nun derlediği veri setinden alınan ve dengelenmiş toplam 226 adet Türkçe haber metninden (113 Sağlık, 113 Teknoloji) oluşmaktadır. Projede ham metinler üzerinde morfolojik analiz yapılmış ve Bag-of-Words (BoW) yöntemiyle özellik çıkarımı gerçekleştirilmiştir.

## ⚙️ NLP Ön İşleme Adımları (Preprocessing)
Metinlerin makine öğrenmesi modelleri tarafından yüksek doğrulukla işlenebilmesi için aşağıdaki NLP adımları sırasıyla uygulanmıştır:
- **Metin Temizleme:** HTML etiketleri, rakamlar ve noktalama işaretleri Regex kullanılarak temizlendi.
- **Tokenizasyon:** NLTK kütüphanesinin Türkçe dil kuralları kullanılarak metinler kelimelerine (token) ayrıldı.
- **Lemmatizasyon:** Türkçe'nin sondan eklemeli yapısına uygun olarak kök bulma işlemi için `zeyrek` morfolojik analizörü kullanıldı.
- **Stopwords:** Metin sınıflandırmada anlamsal bir ağırlığı olmayan bağlaç ve edatlar (ve, ama, gibi vb.) filtrelendi.

## 🚀 Modeller ve Performans
Veri seti eğitim (%90) ve test (%10) olarak ayrılmış olup, çıkarılan özellikler üzerinde iki farklı sınıflandırma algoritması eğitilmiştir:
- **Multinomial Naive Bayes (NB):** Frekans bazlı güçlü yapısıyla **%95.65** Doğruluk (Accuracy) elde etmiştir.
- **Support Vector Machines (SVM):** Lineer kernel (SVC) kullanılarak yüksek boyutlu özellik uzayında **%91.30** Doğruluk (Accuracy) sağlamıştır.

## 📂 Proje Dosya Yapısı
```text
├── Classification/
│   ├── saglik/          # 113 adet sağlık haberi (.txt dosyaları)
│   └── teknoloji/       # 113 adet teknoloji haberi (.txt dosyaları)
├── main.py              # Veri işleme, model eğitimi ve değerlendirme ana scripti
├── requirements.txt     # Projenin çalışması için gerekli Python kütüphaneleri
└── README.md            # Proje dokümantasyonu (Bu dosya)
