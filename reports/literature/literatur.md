# Elektrikli araç şarjında doluluk tahmini için karşılaştırma notu

Bu hedefli tarama 21 Aralık 2026 tarihinde yapıldı. Aşağıdaki değerler yayınların kendi değerlendirmelerinden gelir. Projenin sonuçlarıyla farkları, yöntem üstünlüğünün ölçüsü olarak kullanılamaz. Özellikle 15 dakikalık örnekleme, 15 dakika ileri tahmin anlamına gelmez.

| Yayın ve kanıt yeri | Hedef ve deney düzeni | Yöntem ve yayımlanan değer | Karşılaştırma sınırı |
|---|---|---|---|
| [1] Ostermann vd. (2022), §2, §3.1 ve §4.1, Şekil 3 çevresi, s. 13–14 | ACN Caltech, 54 nokta, 1 Aralık 2018 – 29 Şubat 2020. Son iki ay sıra ile doğrulama ve test. 15 dk aralık içinde oturum görülmesi. | Genişletilmiş özelliklerle XGBoost, noktalar arası medyan F1 **0,49**. Yazarlar tarihsel ortalamaya göre farkı küçük buluyor. | Aynı saha. Bir saat ileri anlık durum ve havuzlanmış F1 ile aynı tanım yok. Referanslar önceki gün, hafta ve tarihsel ortalama. Son saat referansı bunlardan farklı. |
| [2] Ma ve Faye (2022), yayın özeti ve yazar sürümü §2–4, Tablo 5, k=6 | Dundee hızlı şarj noktaları, 5 Mart – 4 Haziran 2018. İlk %70 eğitim, son %30 test. Altı adet 10 dk adım, toplam 1 saat. 10 çalıştırma ortalaması. | Hibrit LSTM doğruluk **0,8187**, F1 **0,7305**. Aynı tabloda RF doğruluk 0,7397, F1 0,6359. | Ufuk aynı. Oturum yapısı, veri çözünürlüğü, şarj gücü ve sınıf oranı farklı. Hibrit ağ, geçmiş ile takvim girdilerini ayrı işler. Projedeki tahmin ortalamasıyla aynı işlem değildir. |
| [3] Li vd. (2025), Technical Validation, Tablo 3, s. 7 | UrbanEV, Shenzhen, bölge doluluk oranı. Saatlik çözünürlük, genişleyen altı zaman dilimi, her dilimde %80/%10/%10. **3 saat** ileri sonuç. | TimeXer MAE **0,0471**, RMSE **0,0832**. Son değer MAE **0,0491**, RMSE **0,0975**. GCN-LSTM MAE 0,0559, RMSE 0,0841. Makaledeki ×10⁻² ölçeği burada uygulandı. | Aynı veri ailesi ve oran hedefi. Tablo 3 ufukları 3, 6, 9 ve 12 saat. Projenin 1 saatlik tek test ayı için aynı protokol yok. 3 saatte GCN-LSTM, son değere göre MAE’de kötü, RMSE’de iyi. |
| [4] Motz vd. (2021), §4–5, Tablo 2–3, Şekil 4 | ACN, 52 işyeri noktası, 15 dk çözünürlük. İlk özellik incelemesinde rastgele eğitim/doğrulama ayrımı. Ayrıca ayrı bir örnek istasyonda Şubat–Mart 2020 döneminde en az üç gün ileri tahmin. | Lojistik regresyon, ilk girdi kümesinde ortalama MCC tüm noktalarda ortak eğitimle **0,817**, nokta başına eğitimle **0,840**. Şekil 4 Brier skorunu da verir. | Bu iki değer model karşılaştırma deneyinden gelir. Ayrı ileri dönem deneyi için raporlanmış toplu test puanları gibi kullanılmamalı. MCC ile F1 farklıdır. |
| [5] Hecht vd. (2021), Denklem 3, §3.2.2 ve Tablo 4, s. 12 | Almanya, 2021 alt kümesi, istasyonun saatlik kapasite-zaman kullanımının en az %50 olması. Rastgele %70/%30. | Haftalık profil, trafik ve hava içeren gradyan artırma doğruluk **0,948**, F1 **0,868**. Haftalık ortalama F1 0,610. | Bir saatlik toplulaştırma, tek soketin gelecek saat başındaki durumu ve kronolojik testten ayrılır. |
| [6] Manai vd. (2024), §2–3, Tablo 1, s. 355 | Paris Belib istasyon durumları, çok sınıflı görev. Eğitim/test ayrımı belirtiliyor, kronolojik sıra ve sabit ileri ufuk doğrulanamıyor. | RF kesinlik **%95,54**, duyarlılık **%95,56**, F1 **%95,41**. | Sınıflar ve tahmin anı farklı. Sabit ufuklu ikili tahmin için doğrudan hedef skor koymaz. |

## Bulguların yorumlanması

- **Öncüller.** [1] aynı sahada basit yöntemin güçlü kalabildiğini, [2] başka tür şarj noktalarında öğrenen ağın güçlü sonuç verebildiğini gösteriyor. [2] Tablo 5’te son gözlemi aynen taşıyan bir karşılaştırıcı yoktur. [3] son gözleme karşı kazanımın metriğe bağlı olduğunu gösteriyor. [4] ACN üzerinde olasılık kalitesinin daha önce incelendiğini gösteriyor. Yalnız model karşılaştırması, birden çok ufuk, Brier kullanımı ya da olasılık tahmini özgünlük iddiasını taşımaz.
- **Araştırılabilecek fark.** Aynı saate ve noktaya ait eşleştirilmiş tahminlerde, karar eşiği doğrulamadan sabitlendiğinde F1 ve Brier hangi durumlarda farklı model seçimlerine yol açıyor? Geçiş anlarını sonradan etiketlemek hatayı açıklar. Gelecekte geçiş olup olmayacağı tahmin anında bilinmez. Geçişlerde son durum kuralı tanım gereği hatalıdır. Kazanımın, durumun değişmediği satırlarda eklenen hataları karşılayıp karşılamadığı bütün testte ayrıca hesaplanmalıdır.
- **Karşı denetim.** Kesin 0/1 son değer, olasılıksal değerlendirmede kolay bir rakip olabilir. Eğitimden öğrenilen iki durumlu geçiş olasılığı veya doğrulamadan kalibre edilmiş son değer ile, aynı zaman bloklarında karşılaştırma daha güçlü bir sınamadır. Brier tek başına kalibrasyon ölçüsü olarak adlandırılmamalıdır. Kayıtsız saatlerin dışlandığı duyarlılık analizi ve farklı test zamanları olmadan veri kaymasına nedensellik veya evrensel üstünlük atfedilmemelidir.

## Veri sürümü

[Dryad değişiklik kaydına](https://datadryad.org/dataset/doi:10.5061/dryad.np5hqc04z) göre 17 Mart 2025 sonrasında bölge düzeyindeki saatlik occupancy.csv oran yerine meşgul şarj noktası sayısını içerir. Bu değişiklik dosya açıklamasındaki eski yüzde ifadesinden daha belirleyicidir. [3] ile anlaşılır karşılaştırma için güncel sayıların karşılık gelen bölge kapasitesine bölünmesi gerekir. 4 Şubat 2026 sürümünde istasyon ve bölge bağını açıklayan station_information.csv eklenmiştir. Dosya adı tek başına yerel kopyanın bütünlüğünü kanıtlamaz.

## Kaynakça ve erişim

[1] A. Ostermann, Y. Fabel, K. Ouan, and H. Koo, “Forecasting Charging Point Occupancy Using Supervised Learning Algorithms,” *Energies*, vol. 15, no. 9, art. 3409, 2022. [DOI](https://doi.org/10.3390/en15093409) · [Yayın PDF’si](https://mdpi-res.com/d_attachment/energies/energies-15-03409/article_deploy/energies-15-03409.pdf)

[2] T.-Y. Ma and S. Faye, “Multistep electric vehicle charging station occupancy prediction using hybrid LSTM neural networks,” *Energy*, vol. 244, part B, art. 123217, 2022. [DOI](https://doi.org/10.1016/j.energy.2022.123217) · [Yayın özeti](https://ideas.repec.org/a/eee/energy/v244y2022ipbs0360544222001207.html) · [Yazar sürümü, Tablo 5](https://arxiv.org/pdf/2106.04986). %81,87 doğruluk yayın özetinde de yer alır. F1, tekrar ve bölme bilgileri erişilebilen yazar metninden kontrol edildi.

[3] H. Li, H. Qu, X. Tan, L. You, R. Zhu, and W. Fan, “UrbanEV: An Open Benchmark Dataset for Urban Electric Vehicle Charging Demand Prediction,” *Scientific Data*, vol. 12, art. 523, 2025. [DOI](https://doi.org/10.1038/s41597-025-04874-4) · [Tablo 3](https://www.nature.com/articles/s41597-025-04874-4/tables/3)

[4] M. Motz, J. Huber, and C. Weinhardt, “Forecasting BEV charging station occupancy at work places,” in *INFORMATIK 2020*, Lecture Notes in Informatics, Bonn, Gesellschaft für Informatik, 2021, pp. 771–781. [DOI](https://doi.org/10.18420/inf2020_68) · [Yayınevi kaydı](https://dl.gi.de/items/df1cb91f-f75d-4cb9-897c-8ceef4f14f5d)

[5] C. Hecht, J. Figgener, and D. U. Sauer, “Predicting Electric Vehicle Charging Station Availability Using Ensemble Machine Learning,” *Energies*, vol. 14, no. 23, art. 7834, 2021. [DOI](https://doi.org/10.3390/en14237834) · [Yayın PDF’si](https://mdpi-res.com/d_attachment/energies/energies-14-07834/article_deploy/energies-14-07834.pdf)

[6] M. Manai, B. Sellami, and S. Ben Yahia, “Accurate Recommendation of EV Charging Stations Driven by Availability Status Prediction,” in *Proceedings of the 19th International Conference on Software Technologies (ICSOFT 2024)*, 2024, pp. 351–358. [DOI](https://doi.org/10.5220/0012752600003753) · [Yayın PDF’si](https://www.scitepress.org/Papers/2024/127526/127526.pdf)

## Norveç verisi ve hedef uyumu

Å. L. Sørensen, I. Sartori, K. B. Lindberg, and I. Andresen, “Electric vehicle charging dataset with 35,000 charging sessions from 12 residential locations in Norway,” *Data in Brief*, vol. 57, art. 110883, 2024. [DOI](https://doi.org/10.1016/j.dib.2024.110883) · [Tablo 1 ve 5](https://pmc.ncbi.nlm.nih.gov/articles/PMC11404051/) · [Kullanılan Zenodo sürümü](https://zenodo.org/records/13896176).

İlk dosya 12 farklı kayıt aralığında 267 kullanıcı ve toplam 35.377 oturum içerir. Yerel Dataset1_charging_reports.csv dosyasının MD5 özeti, Zenodo’nun yayımladığı `8bb7463d760cc846271b1ed9bdf808fd` ile eşleşti. Kullanıcı kimliği bir şarj noktası kimliği sayılmaz. Farklı kapsam tarihleri, tüm konumları tüm saatlerde sıfırla doldurma yoluyla birleştirmeyi sakıncalı kılar. Bu taramada aynı sürümle aynı lokasyonlarda saat başına bağlı araç sayısını aynı protokolle öngören bir kıyas doğrulanmadı. Enerji tahmini sonuçları araç sayısı hatasıyla karşılaştırılmamalıdır.

## Tarama kapsamı

Tavily CLI aramaları 16 sorguda 99 sonuç ve 82 farklı URL döndürdü. Tekrarlanan ve farklı sürümlere ait bağlantılar bağımsız çalışma sayılmadı. Yayın sayfaları, tablo metinleri ve açık yazar kopyaları incelendi. Web aramasıyla özellikle [2] ve [3] çapraz kontrol edildi. Altı karşılaştırma yayını hedefe, veri setine veya basit yönteme yakınlık ve sayısal sonucun izlenebilirliği ölçütlerine göre seçildi. Tüm sonuçlar tam metin düzeyinde taranmadı. Bu sayı sistematik derleme veya kapsamlı bir özgünlük garantisi oluşturmaz. İlk makale planındaki Mansour ve 25 model eşleştirmesi doğrulanamadığı için kullanılmadı.

### Tavily sorguları

- `ACN Caltech Occupancy prediction Ostermann Naive forecast F1`
- `ACN Caltech occupancy prediction F1 charging connector Mansour`
- `UrbanEV Shenzhen dataset forecasting occupancy rate MAE RMSE benchmark`
- `Brier score availability charging stations using persistence probabilities prediction availability transition model`
- `ACN-Data occupancy F1 charging point availability prediction Caltech class`
- `EV charging station availability prediction Brier scoring predictive charging points machine learning`
- `UrbanEV occupancy forecasting MAE 1h zone 275 region charging`
- `forecasting BEV charging station occupancy at work places score brier ACN Schneider`
- `Availability charging occupancy station EV Brier score prediction point charging point availability probability one hour Ma`
- `multistep electric vehicle charging station occupancy 81.87 Elsevier Ma Dundee 2022`
- `Ma Faye energy 123217 multistep EV occupancy Dundee pdf OR OR`
- `Mansour electric vehicle occupancy forecast Caltech 25 models charging station 2026`
- `EV charging occupancy persistence forecasting classification availability persistence charging stations probabilities Brier score`
- `EV charging occupancy regime shifts station availability  covid ACN Caltech predict probability 2026`
- `connected EVs Norway charging Sørensen forecasting number of connected EVs 35,377 12 locations forecasts residential`
- `Dataset 35,377 forecast occupied temporal charging norway connected charging sessions charging report`
