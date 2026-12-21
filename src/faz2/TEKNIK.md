# Faz 2 deneylerinin yeniden üretimi

Komutları proje kökünde, bağımlılıkları kurulu Python ortamında çalıştırın. Eğitim yerel sonuçları aynı adla yeniden yazar. macOS üzerinde XGBoost için libomp gerekir.

```bash
python -m pytest tests/test_faz2_pipeline.py -q
python -m src.faz2.train
python -m src.faz2.demo --dataset acn
python -m src.faz2.demo --dataset urban --row 87799
python -m src.faz2.demo --dataset norway
```

Tek görev için eğitime `--datasets acn` eklenebilir. Demo yerel ham dosyaları ve eğitimin ürettiği modelleri kullanır. Yalnız kendi ürettiğiniz güvenilir joblib dosyalarını açın. Satır verilmezse demo ACN için hibritin doğru ve yanlış tahmin ettiği ilk gözlenmiş değişimleri, regresyonda son değerle hibrit arasındaki en büyük mutlak hata farklarını iki yönde gösterir. Bu örnekler ortalama başarının temsili değildir.

## Hedef ve bölmeler

Her satır bir hedef saati t ve bir birimdir. Tahmin t−1 gözlemi alındıktan sonra yapılır. Test ilerledikçe önceki gerçek gözlemler güncellenir, ağırlıklar sabit kalır. İlk 168 saat geçmiş oluşturur. Tüm modeller aynı satırlarda ölçülür.

| Görev | Hedef | Eğitim / doğrulama / test |
|---|---|---|
| acn | Caltech, 55 noktada [bağlanma, ayrılma) içindeki saat başı 1, diğerleri 0 | UTC 02.05.2018 11–30.09.2019 / 01.10.2019–29.02.2020 / 01.11.2020–14.09.2021 03 |
| urban | Shenzhen, 275 bölge, saatlik dolu nokta sayısı / charge_count | Çin yerel 08.09–31.12.2022 / Ocak 2023 / Şubat 2023 |
| norway | ASK, BAR, BOD, OSL_S ve TRO_R için bağlı oturum sayısı | Oslo yerel Ocak–Eylül 2019 / Ekim–Kasım 2019 / 01.12.2019–30.01.2020 |

ACN'de Mart–Ekim 2020 hedefleri dışarıda kalır. Kasım başı gecikmeleri ekim sonundaki kayıt yokluğunu sıfır olarak taşır. Kayıtsız ya da devre dışı noktalar gözlenen boşluklardan ayrıştırılamaz. UrbanEV dağıtıcının temizlediği saatlik tabloyu kullanır. Kaynak temizliğinin gerçek zamanlı yapılabildiği varsayılmamalıdır. Norveç'te ortak gözlem aralığını kapsayan beş lokasyon seçilmiştir. Dataset1 içindeki bu 25.312 oturumdan 31'i eksik, belirsiz veya geçersiz zaman nedeniyle elenmiştir. Avrupa/Oslo saatleri UTC'ye çevrilir, bağlantı ve ayrılışlar yukarı yuvarlanır, kümülatif net giriş sayılır. ACN ve Norveç'te 168 saatlik gecikme yaz saati geçişlerinde aynı yerel saate denk gelmeyebilir.

## Model sözleşmesi

- Girdi 12 sayıdır. Gecikmeler 1, 2, 3, 24, 168 saat, son 6 ve 24 saatin ortalaması, hedefin yerel saati ve haftanın günü için sinüs ve kosinüs, hafta sonu göstergesi. Kimlik, oturum sonu bilgisi, hava ve fiyat yoktur.
- `persistence` ve `prev_week` eğitimsiz referanslar olup son değeri ve 168 saat önceki değeri kopyalar. ACN için bu çıktılar keskin 0/1 olasılıklardır.
- `linear` eğitim kümesiyle StandardScaler ve lojistik regresyon (L2, C=1, L-BFGS, en çok 1000 tur) veya en küçük kareler regresyonudur.
- `rf` 60 ağaç, derinlik üst sınırı 12, yaprakta en az 20 satır, her ağaç için iadeli %30 örnek, her bölmede √12'nin tam kısmı kadar özellik adayı kullanır. Bölme ölçütü Gini veya karesel hatadır.
- `xgb` histogram yöntemi, 120 ağaç, derinlik 5, öğrenme oranı 0,08, satır payı 0,85 ve ağaç başına özellik payı 0,9 kullanır. Amaç ikili lojistik kayıp veya karesel hatadır.
- `bilstm` t−24…t−1 dizisini iki yönde okur. Dizi eğitim hedefinin ortalama ve standart sapmasıyla, 12 özellik ise kendi eğitim sütunlarıyla standartlaştırılır. Tek katmanın 8+8 son gizli değeri ile 12 özellik birleşir. Tam bağlı 28→16 ReLU→1 çıkışı ACN için logit, diğerlerinde ham sayıdır. Adam, sabit 0,003, 4 epok, 2048 satır (Norveç 256), BCEWithLogits veya MSE. En düşük doğrulama kayıplı epok saklanır. ACN'de çıkarımda sigmoid uygulanır.
- `hybrid` XGBoost ve BiLSTM tahminlerini eşit ağırlıkla ortalar. Regresyon tahminleri birleşmeden önce UrbanEV'de [0,1], Norveç'te [0,∞) aralığına kırpılır.
- NumPy ve PyTorch tohumu 42, ağaç tohumları 42. Görev başına tek CPU koşusu, sabit mimariler, hiperparametre taraması yoktur. ACN için her öğrenilmiş çıktıdaki eşik doğrulamada F1'i en yüksek yapan en küçük skordur. Karar skor ≥ eşik olduğunda 1'dir. Eğitimsiz referansların eşiği 0,5'tir. Testte eşik değiştirilmez.

## Çıktıları okuma

`reports/faz2/{acn,urban,norway}.json` bölme boyutlarını, sürümleri, epok kayıplarını, eşikleri ve tüm satırlar üzerinden hesaplanan metrikleri içerir. `positive` hedefi sıfırdan büyük satır sayısıdır. Yerel `*_val.npz` ve `*_test.npz` dosyalarında `hour` ve `id` eksenleri, `y` ve yedi tahmin matrisi bulunur. Satır sırası saat, sonra birimdir. Saatler ACN ve Norveç için UTC, UrbanEV için Çin yerel saatidir. Modeller ve satır düzeyindeki dosyalar Git dışında kalır.

İlk yerel çalıştırmada önceki hafta referansı kayıtlı ayrımlardaki lag168 sütunundan eğitim sonrasında eklendi. Kaydedilen süre bu ek hesaplamayı içermez. Güncel komut iki referansı birlikte üretir. Mac üzerinde doğrusal modelde matris çarpımı uyarıları görüldüğünden 1.023.345 doğrulama ve test satırında katsayılarla doğrudan çarpım toplamı ayrıca denetlendi. Kaydedilen doğrusal tahminlerle en büyük mutlak fark 0,00000431'in altındaydı. Bütün kayıtlı tahminler sonludur.
