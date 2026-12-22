# Validation veri provenance değerlendirmesi

## İncelenen bölüm

- Veri kökü: kullanıcının dışarıdaki clean_v2 projesi
- Bölüm: `val`
- Görüntü sayısı: 753
- Bu deneyde clean_v2 `test` bölümü kullanılmadı.
- Görüntüler veya etiketler Model_B içine kopyalanmadı ve değiştirilmedi.

## YOLO eğitimi

Model B config dosyaları clean_v2 `data.yaml` dosyasını hem `data` hem de `clean_data` olarak gösteriyor; bu, validation bölümünün model doğrulamasında kullanılabildiğini gösterir. Mevcut temiz veri raporu eğitim/validation/test arasında sıfır exact-hash çapraz bölme grubu bildiriyor; ancak bu çalışma alanında YOLO eğitim komutunun bu ağırlığı üretirken hangi snapshot ile çalıştığını kesinleştiren tam eğitim kaydı yok. Bu nedenle validation tamamen bağımsız bir model geliştirme bölümü kabul edilmedi.

## Learned gate ve OOD kalibrasyonu

Eski OOD metadata kayıtlarında learned gate için ayrı source-group OOF ve `policy_calibration` ayrımı, ayrıca bilinen/proxy crop sayıları bulunuyor. Aktif `models/ood/e5b_v1/model.json` içinde politika eşiklerinin `policy_calibration` bölmesinden geldiği yazıyor. Bu kayıtlar clean_v2 `val` yolunu açıkça gate eğitimi olarak göstermiyor; yine de kullanılan tüm kaynakların bu validation bölümünden bağımsız olduğu kanıtlanamadığı için deney sonuçları keşifseldir.

## KNN/reference bank

Aktif reference bank, OOD paketinin sabit varlığıdır ve runtime tarafından yükleniyor. Bankanın clean_v2 `val` görüntülerinden üretildiğini gösteren açık bir kayıt bulunamadı; fakat bankanın kaynak görüntülerinin clean_v2 ile çakışmadığı da kanıtlanamadı. Bu nedenle KNN tarafı için de bağımsızlık iddiası yapılmadı.

## UNKNOWN değerlendirmesi

Bağımsız, etiketli ve dört Model B sınıfından ayrılmış bir UNKNOWN benchmarkı bulunmadı. Bu nedenle politikaların bilinmeyen türleri reddetme başarısı, yanlış kabul oranı veya güvenlik maliyeti bu raporda doğrulanmış değildir.

## Sonuç

Bu klasördeki sonuçlar mevcut davranışın bilinen sınıflarda gereksiz ret eğilimini inceleyen kontrollü bir keşif deneyidir. Hiçbir alternatif politika `src/ood` runtime’ına bağlanmamış, eşikler değiştirilmemiş ve üretim politikası seçilmemiştir. Üretim kararı için ayrı geliştirme verisi ve bağımsız UNKNOWN benchmarkı gereklidir.
