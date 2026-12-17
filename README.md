# Elektrikli Araç Şarj İstasyonlarında Doluluk Tahmini

Caltech ACN-Data ile bir şarj noktasının bir sonraki saat başında dolu mu boş mu olacağını tahmin ediyoruz. Norveç konut şarjı ve UrbanEV verileri ikinci ve üçüncü veri seti olarak inceleniyor.

Ekip: Ege Arhan Yıldızalkan, Mahmud Selman Şahin

## Kurulum

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name ev-doluluk --display-name "Python (EV Doluluk)"
```

## Veri

Ham veri repoda yok (`data/raw/` git dışı).

- ACN-Data: [ev.caltech.edu/dataset](https://ev.caltech.edu/dataset) sayfasında Caltech seçip çeyrek çeyrek indiriyoruz (büyük aralıkta dosya yarıda kesiliyor). Dosyalar `data/raw/acn/caltech_2018_Q2.json` ... `caltech_2021_Q3.json`, toplam 14 dosya ve 31.424 oturum. Ayrıntı: `yapilanlar.md`.
- Norveç: [doi.org/10.5281/zenodo.13896176](https://doi.org/10.5281/zenodo.13896176), dosyaları `data/raw/` altına koy.
- UrbanEV: [doi.org/10.5061/dryad.np5hqc04z](https://doi.org/10.5061/dryad.np5hqc04z), `data/raw/UrbanEVDataset/` altına koy.

Veri setlerinin alanları, tarih aralıkları ve lisansları `data/VERI_SETLERI.md` içinde.

## Çalıştırma

Notebook'lar sırayla:

1. `notebooks/01_veri_inceleme.ipynb` ilk veri hazırlama ve random forest denemesi
2. `notebooks/02_selman_kontrol.ipynb` bağımsız kontrol
3. `notebooks/03_kapsama_2020.ipynb` kayıt boşlukları
4. `notebooks/04_eda_grafikleri.ipynb` EDA
5. `notebooks/05_model_verisi_ve_baseline.ipynb` model tablosu, train/val/test bölmesi, doğrulama sonuçları
6. `notebooks/06_norvec_eda.ipynb` Norveç verisi
7. `notebooks/07_urbanev_eda.ipynb` UrbanEV keşif analizi
8. `notebooks/08_urbanev_on_isleme.ipynb` UrbanEV bölge tablosu ve bölme

Testler:

```bash
python -m pytest tests -q
```

## Klasörler

- `src/load_data.py` oturumları okur, kalite kontrolü yapar, saatlik doluluk matrisi üretir
- `src/split.py` train/val/test tarih sınırları
- `src/urbanev.py` UrbanEV bölge tablosu, özellikler ve bölme
- `src/features/` takvim, hava durumu ve lag özellikleri
- `tests/` birim testleri
- `reports/figures/` rapor görselleri

Haftalık plan `ROADMAP.md`, yapılanlar `yapilanlar.md` içinde.

## Caltech test karşılaştırması

[17 Aralık 2026: gerçek test sonuçları, hata sayıları ve yeniden çalıştırma](reports/caltech-faz2-sonuclari.md).

Ham ACN dosyaları yerindeyken repo kökünden:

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
