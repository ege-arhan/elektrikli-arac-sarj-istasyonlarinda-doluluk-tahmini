# Ek deneyler: veri doğrulama, hiperparametre, özellik önemi ve hata analizi

Hazırlayan: Mahmud Selman Şahin (241230008). Bu dosya Faz 2 ana sonuçlarının üzerine yazmaz. Ana sonuçlar `reports/faz2/acn.json` dosyasında kalır. Buradaki deneyler aynı veri bölmesini, aynı özellikleri ve aynı tohumu (42) kullanır.

## 1. Deney düzeni

- **Veri.** Caltech ACN, 55 şarj noktası, saatlik ikili doluluk.
  - Eğitim: 2 Mayıs 2018 – 30 Eylül 2019, 681.835 satır, doluluk oranı %20,6.
  - Doğrulama: 1 Ekim 2019 – 29 Şubat 2020, 200.640 satır, doluluk oranı %11,4.
  - Test: 1 Kasım 2020 – 14 Eylül 2021, 418.660 satır, doluluk oranı %2,4.
- **Ara dönem.** Mart–Ekim 2020 dışarıda bırakıldı; pandemi kapanması kullanım düzenini kırıyor. Bu boşluk ayrıca doğrulama ile test arasında bilgi taşınmasını önler.
- **Girdiler.** 12 özellik:
  - Gecikmeler: 1, 2, 3, 24 ve 168 saat önceki doluluk.
  - Hareketli ortalamalar: son 6 ve son 24 saat.
  - Takvim: saat ve haftanın günü için sin/cos, hafta sonu bayrağı.
  - Hepsi yalnızca tahmin edilen saatten önceki gözlemlerden hesaplanır.
- **Karar eşiği.** Her modelde doğrulama F1'ini en yükselten eşik seçilir ve teste aynen uygulanır. Test kümesi hiçbir seçimde kullanılmaz.

## 2. Veri doğrulama (notebook 09)

[`notebooks/09_selman_veri_dogrulama.ipynb`](../../notebooks/09_selman_veri_dogrulama.ipynb), UrbanEV ve Norveç verisinin modele girmeden önceki tutarlılığını sınar.

### 2.1 UrbanEV kapasite

- Bölge tablosundaki kapasite (23.441), ham envanterin bölgelere göre toplamına eşit.
- Ham envanter 1.682 istasyon ve 24.798 nokta içeriyor. Bunlardan 95 istasyon (1.357 nokta) hiçbir bölgeye düşmüyor.
- Temizlenmiş envanterde 1.362 istasyon ve 17.532 nokta kalıyor. Çıkarılan 225 bölge içi istasyon 5.909 nokta taşıyor.
- Gözlenen doluluk hiçbir bölgede temizlenmiş kapasiteyi aşmıyor.
  - 121 bölgenin 43'ünde tepe doluluk temizlenmiş kapasiteye tam eşit.
  - Hiçbir bölge kayıtlı kapasiteye ulaşmıyor.
- **Sonuç.** Doluluk sayımı temizlenmiş envanterle üretilmiş görünüyor. Kayıtlı kapasiteyle hesaplanan oran sistematik olarak düşük kalıyor. İki payda arasındaki oran farkı ortalama 0,10, en çok 0,81.

### 2.2 UrbanEV eksik veri ve aykırı değerler

- Ham 5 dakikalık kayıtların %21,2'si eksik; Şubat 2023'te bu oran %43,1'e çıkıyor.
- Temizlikte çıkarılan istasyonlarda ortalama eksiklik %73,5. Kalan istasyonlarda %11,9.
- Aykırı değerler:
  - Hücrelerin %0,079'unda |z| > 4.
  - Bir saatte 0,5'ten büyük 3.724 sıçrama var.
  - 184 bölgede değer 24 saat veya daha uzun süre sabit kalıyor.

### 2.3 Norveç verisi

- Toplam 35.377 oturum var. Seçilen 5 konumda 25.312 oturum bulunuyor.
- Bunlardan 31'i atıldı: 28'inde çıkış zamanı eksik, 3'ü yaz saatine geçişte var olmayan bir saatte başlıyor.
- 1.082 oturum bir saatten kısa; saatlik doluluğa dönüştürülürken kısmi saat olarak sayılıyor.

### 2.4 Öneri

UrbanEV doluluk oranını 17.532 noktalık temizlenmiş paydayla yeniden üretmek ve modelleri bu oranla yeniden eğitmek gerekir. Bu değişiklik ana sonuçları değiştireceği için Faz 2 kapsamında yapılmadı; sınırlılık olarak bırakıldı.

## 3. Random Forest hiperparametre deneyi

Komut: `python -m src.rf_optimization`. Çıktılar:

- [`reports/faz2/rf_optimization.csv`](rf_optimization.csv)
- [`reports/figures/rf_optimization.png`](../figures/rf_optimization.png)

Izgara n_estimators {50, 100, 150} × max_depth {8, 12} şeklindedir. Diğer ayarlar ana modelle aynı: min_samples_leaf 20, max_samples 0,3, max_features sqrt. Eğitim süresi üç tekrarın medyanıdır.

| Ağaç | Derinlik | Eşik | Doğrulama F1 | Kesinlik | Duyarlılık | Eğitim (sn) |
|---|---|---|---|---|---|---|
| 50 | 8 | 0,477 | 0,84550 | 0,8340 | 0,8573 | 1,61 |
| **50** | **12** | 0,492 | **0,84588** | 0,8372 | 0,8548 | 1,96 |
| 100 | 8 | 0,466 | 0,84548 | 0,8340 | 0,8573 | 2,74 |
| 100 | 12 | 0,494 | 0,84575 | 0,8372 | 0,8545 | 2,96 |
| 150 | 8 | 0,465 | 0,84557 | 0,8342 | 0,8573 | 4,07 |
| 150 | 12 | 0,484 | 0,84579 | 0,8362 | 0,8556 | 4,44 |
| 60 | 12 (ana model) | 0,490 | 0,84584 | 0,8370 | 0,8549 | 1,90 |

Doğrulama F1'ine göre en iyi ayar 50 ağaç ve derinlik 12 oldu. Yalnızca bu ayar teste uygulandı:

- F1 0,72939, kesinlik 0,72624, duyarlılık 0,73257, doğruluk 0,98704.
- Ana model (60/12) testte F1 0,72956 almıştı.

### Yorum

- **Fark gürültü düzeyinde.** Izgaradaki en iyi ve en kötü doğrulama F1'i arasındaki fark 0,0004. Aynı ayarın 5 farklı tohumla eğitilmesi yaklaşık ±0,0001 oynama veriyor. Bu yüzden 50/12 seçimi gerçek bir üstünlük değil, en iyi ayarlar grubundan biri olarak okunmalıdır.
- **Derinlik.** 12, 8'e göre her ağaç sayısında biraz daha iyi. Derinlik 8 daha yüksek duyarlılık (0,857) ama daha düşük kesinlik (0,834) veriyor. Daha sığ ağaçlar olasılıkları daha kaba gruplara ayırır; eşik daha aşağıda kalır ve model "dolu" demeye daha yatkın olur.
- **Ağaç sayısı.** F1'e etkisi yok, eğitim süresi ise neredeyse doğrusal artıyor (50 ağaçta 1,6–2,0 sn, 150 ağaçta 4,1–4,4 sn). Ağaç sayısı ortalamanın varyansını azaltır. Burada tek bir güçlü özellik (lag1) karar sınırını belirlediği için ağaçlar zaten benzer kararlar veriyor ve ek ağaç yeni bilgi getirmiyor.
- **Pratik sonuç.** Ana modeldeki 60 ağaç ve derinlik 12 değişmeden kalabilir. Daha büyük orman yalnızca hesap maliyetini artırır.

## 4. Özellik önemi

Komut: `python -m src.feature_importance`. Çıktılar:

- [`reports/faz2/feature_importance.csv`](feature_importance.csv)
- [`reports/figures/feature_importance.png`](../figures/feature_importance.png)

İki ölçü kullanıldı:

- **Gini (safsızlık) önemi:** eğitim sırasında ağaçların bölünmelerinden hesaplanır.
- **Permutation importance:** doğrulama kümesinde bir sütun karıştırıldığında F1'in ne kadar düştüğünü ölçer. Eşik sabit tutulur.

| Özellik | Gini önemi (sıra) | F1 düşüşü (sıra) |
|---|---|---|
| lag1 | 0,434 (1) | **0,5835** (1) |
| mean6 | 0,104 (3) | 0,0086 (2) |
| hour_sin | 0,021 (7) | 0,0026 (3) |
| lag168 | 0,054 (5) | 0,0021 (4) |
| hour_cos | 0,048 (6) | 0,0020 (5) |
| lag24 | 0,020 (8) | 0,0020 (6) |
| mean24 | 0,020 (9) | 0,0019 (7) |
| dow_sin | 0,005 (10) | 0,0011 (8) |
| weekend | 0,004 (11) | 0,0005 (9) |
| dow_cos | 0,002 (12) | 0,0004 (10) |
| lag3 | 0,081 (4) | 0,0004 (11) |
| lag2 | 0,207 (2) | 0,0004 (12) |

Permutation 5 tekrarla yapıldı; standart sapmalar 0,0021'in altında. Başlangıç doğrulama F1'i 0,8458, eşik 0,490.

Gruplar birlikte karıştırıldığında F1 düşüşü:

- Kısa geçmiş (lag1–3, mean6): 0,708
- Günlük geçmiş (lag24, mean24): 0,0027
- Takvim (saat, gün, hafta sonu): 0,0034

### Yorum

- **lag1 baskın.** Doğrulamada önceki saat doluyken bu saatin de dolu olma olasılığı 0,843, önceki saat boşken 0,02. Bir şarj oturumu genellikle birkaç saat sürdüğü için doluluk güçlü bir süreklilik taşıyor.
- **İki ölçü farklı şey söylüyor.** Gini, lag2 ve lag3'e yüksek önem veriyor. Permutation'da ise bu sütunlar tek başına karıştırılınca F1 neredeyse değişmiyor. Neden: lag2 ve lag3, lag1 ile güçlü biçimde ilişkili. Biri bozulunca model diğerlerinden aynı bilgiyi alıyor. Gini önemi bu tür ortak bilgiyi sütunlar arasında paylaştırır ve sürekli ya da çok değerli sütunları kayırma eğilimindedir. Bu yüzden karar için permutation ve grup permutation sonuçları daha güvenilirdir.
- **Takvim, günlük ve haftalık geçmiş küçük ama sıfır değil.** En çok geçiş anlarında, yani son saatin bilgi vermediği durumlarda işe yarıyorlar.

## 5. Hata analizi

Komut: `python -m src.error_analysis`. Çıktılar:

- [`reports/faz2/hourly_error_analysis.csv`](hourly_error_analysis.csv)
- [`reports/faz2/error_examples.tsv`](error_examples.tsv)
- [`reports/figures/hourly_error_analysis.png`](../figures/hourly_error_analysis.png)

Analiz ana RF modelinin test tahminleri üzerinde yapıldı. Karışıklık matrisi `acn.json` ile birebir aynıdır: TN 405.920, FP 2.756, FN 2.668, TP 7.316.

### 5.1 Model neden son saat kuralına eşit?

- RF ile "son saatin değerini tekrar et" kuralı test satırlarının %99,964'ünde aynı kararı veriyor.
- Yanlış "boş" tahminlerinin %99,4'ünde önceki saat boştu.
- Yanlış "dolu" tahminlerinin %97,13'ünde önceki saat doluydu.
- Hataların neredeyse tamamı geçiş saatlerinde oluyor: model "kullanım başladı" ve "kullanım bitti" anlarını önceden göremiyor.
- Son üç saati boş olup bu saatte dolan 2.354 yeni başlangıç var. Model bunlardan yalnızca 36'sını yakalıyor (%1,5).

Bu yüzden RF'nin test F1'i (0,7296), XGBoost (0,7304) ve son saat kuralının (0,7304) F1'i neredeyse aynı. Saatlik ölçekte mevcut 12 özellik, geçiş anını önceden haber veren bir sinyal taşımıyor.

### 5.2 Saat ve gün türüne göre hata

| Dilim | Hata oranı | F1 | Not |
|---|---|---|---|
| Hafta içi | %1,46 | 0,742 | |
| Hafta sonu | %0,89 | 0,661 | Yanlış boş oranı 0,338 |
| Saat 16 | %2,00 | **0,822** | Uzun süren öğleden sonra kullanımları |
| Saat 9 | %2,44 | **0,433** | FN tepe noktası (336). Son saat kuralı 0,395 |
| Saat 18 | %2,90 | 0,649 | FP tepe noktası (402) |

Yorum:

- **Sabah 9.** İşyerine gelen araçların şarja takıldığı saat; yeni başlangıçlar burada yoğunlaşıyor. Önceki saat boş olduğu için model "boş" diyor ve kaçırıyor. Hafta içi 9'da duyarlılık 0,29.
  - RF bu saatte son saat kuralından biraz daha iyi (0,433'e karşı 0,395). Takvim ve haftalık gecikme burada küçük bir katkı sağlıyor.
- **Akşam 18.** İş çıkışında araçlar ayrılıyor. Önceki saat dolu olduğu için model "dolu" demeye devam ediyor ve yanlış alarm veriyor. Hafta içi 18'de kesinlik 0,51.
- **Öğleden sonra 16.** Oturumlar sürüyor ve süreklilik en güçlü durumda, bu yüzden F1 en yüksek.
- **Hafta sonu.** Doluluk daha seyrek ve düzensiz. Hata oranı düşük, çünkü çoğu saat zaten boş. F1 ise düşük, çünkü az sayıdaki kullanımın üçte biri kaçırılıyor. Bu fark, düşük hata oranının iyi model anlamına gelmediğini gösteriyor.

### 5.3 Gerçek örnekler

Saatler yerel saatle (Pasifik) verilmiştir.

| Tür | Zaman ve nokta | Olasılık | Açıklama |
|---|---|---|---|
| Doğru dolu | 4 Tem 2021 05:00, nokta 33 | 0,996 | Süren kullanım; lag1 = 1 |
| Doğru dolu | 9 Eyl 2021 09:00, nokta 20 | 0,637 | Yeni başlangıç. Dün ve geçen hafta aynı saatte doluydu (lag24 = lag168 = 1). Haftalık düzen işe yarıyor |
| Doğru boş | 21 Mar 2021 06:00, nokta 49 | 0,002 | Geçen hafta doluydu, model son saatin boş olmasını daha ağır tartıyor |
| Yanlış dolu | 26 Tem 2021 10:00, nokta 16 | 0,992 | Kullanım bitti; model sürdüğünü varsaydı |
| Yanlış boş | 15 Ağu 2021 06:00, nokta 4 | 0,0006 | Yeni başlangıç; hiçbir girdi haber vermiyor |
| Yanlış boş | 22 Ara 2020 20:00, nokta 16 | 0,451 | Süren kullanım, olasılık eşiğin hemen altında kaldı |

## 6. Testler

`tests/test_additional_analysis.py` 11 test içerir:

- Caltech ve UrbanEV bölmelerinin sıralı ve kesişmez olduğu.
- Gelecek sızıntısı olmadığı: hedef saat ve sonrası değiştirilince önceki özellikler değişmiyor.
- Gecikme sütunlarının kaydırılmış hedefe eşit olduğu.
- Oranların 0–1 arasında kaldığı.
- Gerçek Caltech bölmelerinin tarihleri. Ham veri yoksa bu test atlanır.
- Ek analiz fonksiyonları: ızgara, seçim, permutation, hata türleri ve özetler.

Tüm test paketi 49 testle geçiyor (38 eski, 11 yeni).

## 7. Sınırlılıklar

1. **Tek veri seti.** Hiperparametre, önem ve hata analizi yalnızca Caltech üzerinde yapıldı. UrbanEV ve Norveç verilerinde sonuçlar farklı olabilir.
2. **Seçim gürültüsü.** Izgaradaki farklar tohum oynamasıyla aynı büyüklükte. Seçilen ayar istatistiksel olarak diğerlerinden ayrışmıyor.
3. **Dağılım kayması.** Test dönemi pandemi sonrasıdır. Doluluk oranı %11,4'ten %2,4'e düşüyor. Bu yüzden doğrulama F1'i (0,846) ile test F1'i (0,730) arasında belirgin fark var. Doğrulamada seçilen eşik test dönemine tam uymayabilir.
4. **UrbanEV paydası.** Mevcut UrbanEV oranları kayıtlı kapasiteyle hesaplandı. Temizlenmiş envanterle yeniden üretilmeleri gerekiyor (§2.4).
5. **Saatlik çözünürlük.** Bir saatten kısa oturumlar ve saat içi geçişler kayboluyor. Yeni başlangıcı önceden görmek için rezervasyon, kullanıcı kimliği, oturum süresi tahmini ([selman_literatur.md](../literature/selman_literatur.md) [D]) ya da komşu nokta bilgisi gibi ek kaynaklar gerekir.
6. **Permutation importance.** Ortak bilgi taşıyan sütunlarda tek sütun önemini düşük gösterir. Bu yüzden grup sonuçlarıyla birlikte okunmalıdır.
