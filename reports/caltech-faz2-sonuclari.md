# Faz 2 • Caltech kronolojik test sonuçları

**Koşu:** 17 Aralık 2026. **Değerlendirme kodu:** [`fb316ad`](https://github.com/ege-arhan/elektrikli-arac-sarj-istasyonlarinda-doluluk-tahmini/commit/fb316ad5d0f93a69727be6e25771c9a47a8b060b).  
**Veri:** [Caltech ACN-Data](https://ev.caltech.edu/dataset), 2018 II. çeyrek–2021 III. çeyrek, 14 dosya, 31.424 benzersiz oturum ve 55 bağlantı noktası. Ham veri depoda yer almıyor. Çeyrek başına beklenen kayıt sayıları [yükleyicide](../src/load_data.py) ve [indirme notlarında](../yapilanlar.md).

Bir satır, bir bağlantı noktasının hedef saat başındaki **kayıtlı** doluluğu. Önceki saat yöntemi son gözlenen saat durumunu sonraki saate taşır. Random Forest eşiği (`0,426213`) yalnız doğrulama setinde dolu sınıfı F1 ile seçildi. Üç yöntem aynı test satırlarında ölçüldü. Bu koşuda Random Forest hava durumu verisi kullanmadı.

## Yapılandırılan sınırlar ve kullanılan saatler

Tüm tarihler UTC, sınırlar dahil.

| Bölüm | Yapılandırılan başlangıç | Yapılandırılan bitiş | Değerlendirme tablosundaki ilk saat | Değerlendirme tablosundaki son saat |
|---|---|---|---|---|
| Eğitim | 1 Mayıs 2018 00.00 | 30 Eylül 2019 23.00 | 2 Mayıs 2018 11.00 | 30 Eylül 2019 23.00 |
| Doğrulama | 1 Ekim 2019 00.00 | 29 Şubat 2020 23.00 | 1 Ekim 2019 00.00 | 29 Şubat 2020 23.00 |
| Test | 1 Kasım 2020 00.00 | 14 Eylül 2021 23.00 | 1 Kasım 2020 00.00 | 14 Eylül 2021 03.00 |

Eğitimde, önceki 168 saatlik geçmişi olmayan ilk satırlar kullanılmadı. Doluluk matrisi testin son günü 03.00'te bittiği için tablodaki 23.00 üst sınırına kadar yapay satır eklenmedi. Puanlanan test, 7.612 saat × 55 bağlantı noktası = 418.660 satır.

## Birincil sonuç: tam test

418.660 satırın 9.984'ü (%2,38) kayıtlı dolu. Pozitif sınıf doluluk.

| Yöntem | Doğruluk | Kesinlik | Dolu yakalama (recall) | F1 | Boş denip dolu çıkan |
|---|---:|---:|---:|---:|---:|
| Hep boş | %97,62 | %0,00 | %0,00 | %0,00 | %2,38 |
| Önceki saat | %98,71 | %73,04 | %73,04 | %73,04 | %0,66 |
| Random Forest | %98,71 | %72,54 | %73,57 | %73,05 | %0,65 |

| Yöntem | Doğru boş (TN) | Yanlış dolu (FP) | Kaçan dolu (FN) | Doğru dolu (TP) |
|---|---:|---:|---:|---:|
| Hep boş | 408.676 | 0 | 9.984 | 0 |
| Önceki saat | 405.985 | 2.691 | 2.692 | 7.292 |
| Random Forest | 405.895 | 2.781 | 2.639 | 7.345 |

“Boş denip dolu çıkan” = FN / (TN + FN), yani modelin **boş dediği** satırlardaki hata oranı; dolu örneklerin kaçırılma oranıyla (1 − recall) aynı değil. “Hep boş” hiçbir dolu tahmini yapmadığı için kesinlik, kodun sıfıra bölme kuralıyla %0 gösterilir.

**Yorum:** Random Forest, önceki saate göre dolu örnekleri toplamda 53 daha az kaçırdı ve 90 daha fazla yanlış dolu alarmı verdi. F1 farkı yuvarlanmış değerlerle 0,01 yüzde puanı; belirgin üstünlük göstermiyor. Hep boş referansı %97,62 doğru görünse de hiçbir dolu örnek yakalamadı.

## Kapsama ve sınırlar

- Testin ilk 168 saatinde 9.240 satır var, kayıtlı dolu örnek yok; dolu sınıfı recall ve F1 ölçülemez. Kayıt olmaması gerçek boşluk kanıtı değil.
- İlk gözlenen dolu saat olan 18 Kasım 2020 22.00 UTC'den başlayan duyarlılık kesiti 395.010 satır. İki yöntemde de FP, FN ve TP sayıları tam testle aynı; ana sonuç bu kesitle değiştirilmedi.
- Bu, tarihsel kayıtlarla tek sahada yapılan kronolojik çevrimdışı bir kıyas. Test aralığı önceki keşiflerle kısmen örtüşüyor; bağımsız dış doğrulama, canlı veri gecikmesi ve başka sahalara genelleme ölçülmedi. Gerçek kullanımda önceki saat bilgisinin zamanında alınması gerekir.

## Yeniden çalıştırma

[Yükleme adımlarına](../yapilanlar.md) göre 14 çeyrek JSON dosyasını `data/raw/acn/` içine koyup repo kökünde çalıştır:

```bash
python -m src.evaluate_caltech --jobs 2 --out reports/caltech_test_metrics.csv
```

Ölçüm ortamı: Python 3.12.16, NumPy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, SciPy 1.18.1, holidays 0.106, joblib 1.6.0 ve tzdata 2026.6. Değerlendirme 12 satır üretir (4 kesit × 3 yöntem). Girdi dosyaları ve üretilen CSV Git'e eklenmez.
