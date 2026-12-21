# Elektrikli Araç Şarj İstasyonlarında Doluluk Tahmini

**Uygulamalı Yapay Zeka, Faz 2**

Ege Arhan Yıldızalkan ve Mahmud Selman Şahin

[Final bildirisi](reports/final/Bildiri.pdf) · [Sunum](reports/final/Sunum.pdf) · [Word](reports/final/Bildiri.docx) · [PowerPoint ve konuşmacı notları](reports/final/Sunum.pptx) · [Yöntem ve parametreler](src/faz2/TEKNIK.md) · [Literatür](reports/literature/literatur.md)

Bir saat sonraki doluluğu beş yöntemle tahmin ettik. Lojistik veya doğrusal regresyon, Random Forest, XGBoost, BiLSTM ve eşit ağırlıklı XGBoost–BiLSTM ortalamasını son saat ve son hafta kurallarıyla aynı satırlarda karşılaştırdık. Her veri kümesinde dört model ayrı ayrı eğitildi. Beşinci yöntem iki modelin tahminlerini birleştirir ve ek eğitim gerektirmez.

| Saatlik hedef | Test büyüklüğü | Son saat | Öğrenen yöntemlerden öne çıkan sonuç |
|---|---:|---|---|
| [Caltech bağlantı durumu](reports/faz2/acn.json) | 418.660 | F1 0,730405 | XGBoost F1 0,730378, hibrit Brier 0,01081 |
| [Shenzhen bölge doluluk oranı](reports/faz2/urban.json) | 184.800 | MAE 0,01733 | Random Forest RMSE 0,03852 |
| [Norveç lokasyon başına bağlı oturum](reports/faz2/norway.json) | 7.320 | MAE 0,7545 | Doğrusal regresyon RMSE 1,3227 |

Caltech’te XGBoost 78 geçişi doğru tahmin etti, durumun sabit kaldığı 109 örnekte yeni hata yaptı. Son saate göre F1 farkının eşlenmiş %95 blok aralığı −0,00140 ile 0,00129 arasında. Son saatin Brier puanı 0,01286. Regresyonda son saat iki veri kümesinde en düşük MAE’yi sağladı. RMSE değerleri ise sırasıyla 0,04385 ve 1,5671 olduğu için büyük hatalara duyarlı bir uygulamada tablodaki öğrenen yöntemler tercih edilebilir.

![Caltech’te son değere göre düzeltilen ve yeni oluşan hatalar](reports/figures/faz2_changes.png)

## Çalıştırma

Python 3.12 kullanın. macOS üzerinde XGBoost için libomp gerekir (`brew install libomp`). Aşağıdaki komutları proje kökünden çalıştırın. Bağımlılıklar ve veriler indirildikten sonra birincil deney için internet bağlantısı gerekmez. Ham verinin konumu aşağıda belirtilmiştir.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-faz2.txt
python -m pytest tests -q
python -m src.faz2.train
python -m src.verify_results --check-raw
python -m src.figures_faz2
python -m src.faz2.demo --dataset acn
python -m src.faz2.demo --dataset urban --row 87799
python -m src.faz2.demo --dataset norway --row 4449
```

Yalnız ACN verisi varsa eğitim komutuna `--datasets acn` ekleyin ve yalnız ACN demosunu çalıştırın. Tam eğitimden sonra macOS üzerinde `./Demo.command` üç görevi birlikte gösterir. Demo geçmiş test saatlerini yeniden hesaplar. Canlı şarj servisine bağlanmaz. Model ağırlıklarını, tekil tahminleri ve ham dosyaları Git dışında tutuyoruz.

- [Hata ayrıştırması ve %95 aralıklar](reports/faz2/acn_diagnostics.json) için 5.000 eşlenmiş çekim, tohum 2026 ve tüm noktaları birlikte tutan 168 saatlik bloklar kullanıldı. Son kısmi blok korundu. Farkın yönü model eksi son saattir. Geçiş bilgisi yalnız sonuçları açıklamak için kullanılır.
- [Ay ve nokta bazlı sonuçlar](reports/faz2/acn_slices.tsv) anonim sıra numarası kullanır. Kayıtlı dolu örneği olmayan kesitlerde F1 ve duyarlılık boş bırakıldı.
- İsteğe bağlı `python -m src.context_check` önceki saatin arşiv havasını [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) üzerinden indirir ve UrbanEV fiyatlarıyla ayrı ayrı [ek XGBoost sınaması](reports/faz2/context.json) yapar. Kullanılan hava kopyasının özeti kaydedilir. Sağlayıcı arşivi sonradan değişebilir.
- [Araştırma eki](reports/research/README.md) dersin üç veri kümesinden ayrı bir protokoldür. Caltech ve Palo Alto için 15, 60, 180 ve 360 dakika ileri tahmin, koşullu olasılık, kapsama duyarlılığı ve eşlenmiş haftalık yeniden eğitim içerir. Bu deneyin Caltech test büyüklüğü 418.330’dur. Tüm ufuklar aynı bölmede kalmalıdır. Ham verisiz sayısal denetim için `python -m src.research.audit` çalışır.

### Ek deneyler (Selman)

Bu komutlar ana sonuçların üzerine yazmaz. Caltech ham verisi `data/raw/acn` altında olmalıdır. UrbanEV ve Norveç verisi notebook için gereklidir; notebook `requirements.txt` içindeki Jupyter ile çalışır.

```bash
python -m src.rf_optimization
python -m src.feature_importance
python -m src.error_analysis
python -m pytest tests/test_additional_analysis.py -q
jupyter execute --inplace notebooks/09_selman_veri_dogrulama.ipynb
```

- `src.rf_optimization`: n_estimators {50, 100, 150} × max_depth {8, 12} ızgarası; seçim doğrulama F1'iyle yapılır, yalnız seçilen ayar teste gider. Çıktı [rf_optimization.csv](reports/faz2/rf_optimization.csv).
- `src.feature_importance`: Gini ve permutation önemi, özellik grupları dahil. Çıktı [feature_importance.csv](reports/faz2/feature_importance.csv).
- `src.error_analysis`: saat ve gün türüne göre hata, doğru ve yanlış örnekler. Çıktılar [hourly_error_analysis.csv](reports/faz2/hourly_error_analysis.csv) ve [error_examples.tsv](reports/faz2/error_examples.tsv).
- Akademik değerlendirme: [selman_ek_deneyler.md](reports/faz2/selman_ek_deneyler.md). Ek literatür: [selman_literatur.md](reports/literature/selman_literatur.md).

Kapsam sınırlıdır. Kayıt yokluğu fiziksel boşluğu kanıtlamaz. Test aralığının bir kısmı önceki keşiflerde görüldü. UrbanEV sağlayıcısının temizleme işlemlerinin canlı kullanımda aynen yinelenebileceği doğrulanmadı. Tek koşu sonuçlarından eğitimler arası belirsizlik çıkarılamaz. Kodlama, kaynak incelemesi ve yazımda üretken yapay zekâ desteği kullanılmıştır.

## Veri

Ham veri repoda yok (`data/raw/` git dışı).

- ACN-Data: [ev.caltech.edu/dataset](https://ev.caltech.edu/dataset) sayfasında Caltech seçip çeyrek çeyrek indiriyoruz (büyük aralıkta dosya yarıda kesiliyor). Dosyalar `data/raw/acn/caltech_2018_Q2.json` ... `caltech_2021_Q3.json`, toplam 14 dosya ve 31.424 oturum. Ayrıntı: `yapilanlar.md`.
- Norveç: [doi.org/10.5281/zenodo.13896176](https://doi.org/10.5281/zenodo.13896176), yalnızca gerçek ölçümleri içeren `data/raw/Dataset1_charging_reports.csv` dosyası gerekir.
- UrbanEV: [doi.org/10.5061/dryad.np5hqc04z](https://doi.org/10.5061/dryad.np5hqc04z), sayı tabanlı sürümü açın. `data/raw/UrbanEVDataset/20220901-20230228_zone-cleaned-aggregated/` altında `zone-information.csv` ve `charge_1hour/{occupancy,e_price,s_price}.csv` bulunmalı. Saatlik doluluk sayısı bölge kapasitesine bir kez bölünür.

İsteğe bağlı `python -m src.urban_capacity` komutu eğitimden sonra [iki envanteri ve hata duyarlılığını](reports/faz2/urban_capacity.json) karşılaştırır. `data/raw/UrbanEVDataset/` altında hem `20220901-20230228_station-raw/` hem de `20220901-20230228_zone-cleaned-aggregated/` klasöründe `station_information.csv` gerektirir. Bu iki ek dosya dahil 21 girdinin aynı sürümde olduğunu kontrol etmek için `shasum -a 256 -c src/faz2/VERI.sha256` çalıştırın. Arşiv biçimi veya satır sıralamasındaki değişiklik de özeti değiştirebilir.

Veri setlerinin alanları, tarih aralıkları ve lisansları `data/VERI_SETLERI.md` içinde.

## Faz 1 keşif defterleri

Eski defter ortamı için `requirements.txt` dosyasını ayrı bir sanal ortamda kullanın. Jupyter içinden bu ortamın çekirdeğini seçin. Gerekirse ortamı etkinleştirip `python -m ipykernel install --user --name ev-doluluk --display-name 'Python (EV Doluluk)'` ile kaydedin. Faz 2 deneylerinin kurulumu yukarıdadır.

Notebook'lar sırayla:

1. `notebooks/01_veri_inceleme.ipynb` ilk veri hazırlama ve random forest denemesi
2. `notebooks/02_selman_kontrol.ipynb` bağımsız kontrol
3. `notebooks/03_kapsama_2020.ipynb` kayıt boşlukları
4. `notebooks/04_eda_grafikleri.ipynb` EDA
5. `notebooks/05_model_verisi_ve_baseline.ipynb` model tablosu, train/val/test bölmesi, doğrulama sonuçları
6. `notebooks/06_norvec_eda.ipynb` Norveç verisi
7. `notebooks/07_urbanev_eda.ipynb` UrbanEV keşif analizi
8. `notebooks/08_urbanev_on_isleme.ipynb` UrbanEV bölge tablosu ve bölme

Tüm testler için Faz 2 ortamına dönün. Eski defterlerin gereksinim listesi PyTorch ve XGBoost içermez.

## Klasörler

- `src/load_data.py` oturumları okur, kalite kontrolü yapar, saatlik doluluk matrisi üretir
- `src/split.py` train/val/test tarih sınırları
- `src/urbanev.py` UrbanEV bölge tablosu, özellikler ve bölme
- `src/features/` takvim, hava durumu ve lag özellikleri
- `tests/` birim testleri
- `reports/figures/` rapor görselleri

Haftalık plan `ROADMAP.md`, yapılanlar `yapilanlar.md` içinde.

## Ön çalışma, 17 Aralık Caltech karşılaştırması

[17 Aralık 2026: gerçek test sonuçları, hata sayıları ve yeniden çalıştırma](reports/caltech-faz2-sonuclari.md).

Bu önceki orman ayarları ve girdileri ortak beş model deneyinden farklıdır. Ham ACN dosyaları yerindeyken repo kökünden çalıştırın.

```bash
python -m src.evaluate_caltech
```

Random Forest eşiği yalnız doğrulama bölümündeki F1 ile belirlenir. Testte
önceki saat tahmini ve her zaman boş diyen basit referans modeliyle aynı
satırlarda karşılaştırılır. Her zaman boş tahmini yüksek accuracy verebilir;
bu yüzden dolu sınıfının recall ve F1 değerlerini ayrıca okuyun. CSV çıktısı
`reports/caltech_test_metrics.csv`; eşik ve hata sayıları da CSV'ye yazılır.

- `test_all`: birincil sonuç, 1 Kasım'dan başlayan tam kronolojik test.
- `test_first_168h` ve `test_after_first_168h`: haftalık geçmişin
  test öncesindeki yetersiz gözlem dönemine dayanıp dayanmadığını ayırır.
- `test_after_records_resume`: 18 Kasım 2020 22.00 UTC'den itibaren
  ayrı bir duyarlılık kontrolü. `03_kapsama_2020.ipynb` ilk Kasım kaydını
  21.37 UTC'de gösterir; saatlik etiketleme bağlantıyı yukarı yuvarlar.
  İlk 430 saatte kayıtlı doluluk görünmemesi istasyonların gerçekten boş
  olduğunu kanıtlamaz. Bu kesit birincil testin yerini almaz.

Tüm kesitlerde aynı model ve doğrulama eşiği kullanılır. `false_free_rate`,
modelin boş dediği satırlar arasında kayıtlı doluluk çıkanların oranıdır
(`FN / (TN + FN)`); hiç boş tahmini yoksa CSV alanı boştur. Dolu
örneklerin kaçırılma oranı (`1 - recall`) farklı bir soruyu yanıtlar.

Kayıtlı dolu örnek olmayan kesitlerde dolu sınıfı recall ve F1, CSV’de
boş (terminalde N/A) bırakılır. Dolu örnek olup hiçbirini yakalayamayan
modelin recall değeri ise gerçekten sıfırdır.
