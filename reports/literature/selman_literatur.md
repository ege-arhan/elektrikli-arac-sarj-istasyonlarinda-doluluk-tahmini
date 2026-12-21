# Ek literatür karşılaştırması (Selman)

Bu not [literatur.md](literatur.md) dosyasındaki altı yayına ek olarak hazırlandı ve onlarla çakışmıyor. Tarama 21 Aralık 2026'da yapıldı. Her DOI aynı gün Crossref kaydından doğrulandı; başlık, yazar, dergi ve yıl kayıtla eşleşiyor. Sayılar yayınların kendi deneylerinden alındı ve hangi bölümden geldikleri belirtildi. Hedef, çözünürlük ve veri bölmesi farklı olduğu için sayılar projemizle doğrudan sıralanamaz. Tablonun amacı yöntem ve değerlendirme seçimlerini karşılaştırmaktır.

## Karşılaştırma tablosu

| Yayın | Veri seti | Hedef ve bölme | Model | Metrik ve yayımlanan değer | Projemizle ilişkisi |
|---|---|---|---|---|---|
| [A] Soldan vd. (2021), IEEE EEEIC, §2–3 | İtalya'da tek şarj istasyonu, üç yılda 1.724 şarj oturumu, 1 dk çözünürlük | 15 dk sonra istasyonun dolu olup olmadığı (ikili). En çok verili yıl eğitim, kalan yıllardan biri akış olarak test (525.601 dakika) | Akışlı lojistik regresyon (Spark MLlib, Kafka). Girdi yalnızca takvim: saat ve ay için sin/cos, iş günü, tatil, haftanın günü | Kesinlik, duyarlılık, F1. Eşik 0,35'te kesinlik ve duyarlılık 0,63–0,67 arasında. Akışlı model, yalnızca geçmişle eğitilen modelden daha yüksek F1 veriyor | Bizim gibi ikili doluluk ve F1 kullanıyor. Ancak son gözlemi girdi olarak kullanmıyor. Bizim permutation sonucumuz bu bilginin F1'in büyük kısmını taşıdığını gösteriyor. Eşik test kümesindeki kesinlik-duyarlılık eğrisinden seçilmiş; biz eşiği doğrulamada sabitliyoruz |
| [B] Wang vd. (2023), *Applied Energy* 340, Tablo 2 | Pekin, Ocak 2018, 76.774 özel EV'nin GPS izinden çıkarılan 1.128 istasyonun şarj talebi | İstasyondaki araç sayısı, 1–5 saat ileri. Kayıtların ilk 2/3'ü eğitim, son 1/3'ü değerlendirme | LSTM; ARIMA ve MLP ile karşılaştırma | RMSE 0,20 / 0,50 / 0,59; MAE 0,12 / 0,21 / 0,28; MAPE %6,83 / %18,31 / %21,57 (LSTM / MLP / ARIMA) | Sayım hedefi için MAE ve RMSE kullanılıyor; bizim ikili hedefimiz için F1 ve Brier daha uygun. MAPE yalnızca gerçek değeri en az 1 olan örneklerde hesaplanmış, boş saatler dışarıda kalıyor. Son değer karşılaştırıcısı yok. Zaman sıralı bölme bizimle aynı mantıkta |
| [C] Qu vd. (2024), *IEEE T-ITS* 25(10), §IV | Shenzhen, 247 trafik bölgesi, 18.061 şarj kazığı, 19 Haziran – 18 Temmuz 2022 (30 gün), 5 dk çözünürlük; UrbanEV ekibiyle aynı kaynak | Bölgesel doluluk (talep), 15/30/45/60 dk ileri. Eğitim/doğrulama/test 6:2:2 | PAG: grafik dikkat (GAT), zamansal örüntü dikkati (TPA-LSTM), fizik bilgili meta-öğrenme ön eğitimi. VAR, Lasso, KNN, FCNN, LSTM, GCN, GCN-LSTM, AST-GAT, STGCN, DCRNN ile karşılaştırma | RMSE, MAPE, RAE, MAE. Dört metrikte en iyi temel modele göre ortalama yaklaşık %6,57 daha düşük hata | Bizim UrbanEV deneyimizin yöntem tarafındaki ileri ucu. Fiyatın talebe etkisini doğru yönde öğrenmek için ön bilgi ekliyor. Komşu bölge bilgisi kullanıyor; bizim modellerimiz her birimi ayrı ele alıyor. Son değer karşılaştırıcısı raporlanmıyor |
| [D] Huber vd. (2020), *Applied Energy* 262, özet | Araç seyir günlükleri ve şarj istasyonu kayıtları | Her şarj için park süresi ve gereken enerji (bir sonraki yolculuk mesafesi), olasılıksal tahmin | Kantil regresyon, eğik kayıplı çok katmanlı algılayıcı, koşullu çekirdek yoğunluk kestirimi | Araç verisi eklenince park süresi doğruluğu %13,7, yolculuk mesafesi %0,56 iyileşiyor; olasılıksal tahmin şarj kesintilerini %7,0'a kadar azaltıyor | Doluluk süresini doğrudan tahmin ediyor. Bizim hata analizimizde yanlış doluların %97'si kullanımın bittiği saatte; oturumun ne zaman biteceğini bilmek bu hatayı hedefler. Olasılıksal çıktı, bizim Brier değerlendirmemizle aynı yöndedir |

Not: [D] için yalnızca yayın özeti okunabildi. Tablodaki değerler özetten alınmıştır.

## Veri kaynağı

[E] Lee vd. (2019), ACM e-Energy. Caltech ACN verisinin kaynak yayınıdır. İşyeri şarjında 30.000'i aşan oturumu tanıtır ve kullanıcı davranışını Gauss karışım modeliyle öğrenmeyi örnek olarak gösterir. Projemizdeki Caltech oturumlarının tanımı ve bağlam bilgisi bu yayına dayanır. Doluluk tahmini sonucu vermediği için tabloya alınmadı.

## Karşılaştırmadan çıkan sonuçlar

1. **Son gözlem neredeyse hiç karşılaştırıcı olarak yer almıyor.** [A], [B] ve [C] modellerini istatistiksel ya da öğrenen modellerle kıyaslıyor. Bizim Caltech testimizde son saati aynen taşıyan kural F1 0,7304 ile en iyi model düzeyinde. Bu kural olmadan raporlanan iyileşmenin ne kadarının gerçek öğrenme olduğu anlaşılamaz.
2. **Hedef türü metriği belirliyor.** Sayım ya da oran hedefi olan [B] ve [C] MAE, RMSE ve MAPE kullanıyor. İkili hedefte ([A] ve biz) F1, kesinlik ve duyarlılık gerekli. Caltech testinde noktaların %97,6'sı boş olduğu için her saate "boş" diyen bir model %97,6 doğruluk alır. Bu yüzden doğruluk tek başına yeterli değildir.
3. **Eşik ve bölme seçimi sonucu değiştirebilir.** [A] eşiği test eğrisinden seçiyor. [B] ve [C] zaman sıralı bölüyor, ancak [C] yalnızca 30 günlük veriyle çalışıyor. Bizim kurulumumuz eşiği doğrulamada sabitliyor ve test dönemini doğrulamadan sekiz aylık bir boşlukla ayırıyor. Bu, daha zor ama daha dürüst bir sınamadır.
4. **Takvim bilgisi tek başına sınırlı kalıyor.** [A] yalnızca takvim değişkenleriyle 0,63–0,67 düzeyinde kesinlik ve duyarlılık bildiriyor. Bizim permutation deneyimizde takvim grubunun tamamı karıştırılınca doğrulama F1'i yalnızca 0,0034 düşüyor; kısa geçmiş grubu karıştırılınca düşüş 0,708. Karşılaştırma farklı veride yapıldığı için kesin değildir, ama iki sonuç aynı yönü gösteriyor.
5. **Uzamsal ve süre bilgisi açık bir gelişim yolu.** [C] komşu bölgeleri, [D] oturum süresini modelliyor. Bizim hatalarımızın büyük kısmı geçiş saatlerinde. Bu iki bilgi geçişleri önceden yakalamaya yardım edebilir.

## Kaynakça

[A] F. Soldan, E. Bionda, G. Mauri, and S. Celaschi, “Short-term forecast of electric vehicle charging stations occupancy using big data streaming analysis,” in *2021 IEEE International Conference on Environment and Electrical Engineering and 2021 IEEE Industrial and Commercial Power Systems Europe (EEEIC / I&CPS Europe)*, 2021, pp. 1–6. [DOI](https://doi.org/10.1109/EEEIC/ICPSEurope51590.2021.9584524) · [Yazar sürümü](https://arxiv.org/abs/2104.12503)

[B] S. Wang, C. Zhuge, C. Shao, P. Wang, X. Yang, and S. Wang, “Short-term electric vehicle charging demand prediction: A deep learning approach,” *Applied Energy*, vol. 340, art. 121032, 2023. [DOI](https://doi.org/10.1016/j.apenergy.2023.121032) · [Yazar sürümü](https://ira.lib.polyu.edu.hk/bitstream/10397/99300/1/Wang_Short-Term_Electric_Vehicle.pdf)

[C] H. Qu, H. Kuang, Q. Wang, J. Li, and L. You, “A Physics-Informed and Attention-Based Graph Learning Approach for Regional Electric Vehicle Charging Demand Prediction,” *IEEE Transactions on Intelligent Transportation Systems*, vol. 25, no. 10, pp. 14284–14297, 2024. [DOI](https://doi.org/10.1109/TITS.2024.3401850) · [Yazar sürümü](https://arxiv.org/abs/2309.05259)

[D] J. Huber, D. Dann, and C. Weinhardt, “Probabilistic forecasts of time and energy flexibility in battery electric vehicle charging,” *Applied Energy*, vol. 262, art. 114525, 2020. [DOI](https://doi.org/10.1016/j.apenergy.2020.114525)

[E] Z. J. Lee, T. Li, and S. H. Low, “ACN-Data: Analysis and Applications of an Open EV Charging Dataset,” in *Proceedings of the Tenth ACM International Conference on Future Energy Systems (e-Energy '19)*, 2019, pp. 139–149. [DOI](https://doi.org/10.1145/3307772.3328313)
