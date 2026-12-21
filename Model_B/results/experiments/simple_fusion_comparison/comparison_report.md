# Model B: basit BioCLIP + KNN + SpeciesNet karşılaştırması

Yeni C sistemi gerçek kodla `src/ood.py` altında çalıştırıldı. Eski OOD zinciri silinmedi ve varsayılan davranışı değiştirilmedi.
A ve B değerleri daha önce aynı veri ve ağırlıklarla üretilmiş doğrulanmış karşılaştırma kayıtlarından alındı; C aynı görüntülerde yeniden çalıştırıldı.

## clean_v2 test sonucu

| Sistem | TP | FP | FN | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_yolo | 469 | 102 | 173 | 0.8214 | 0.7305 | 0.7733 | 0.7379 | 0.5822 |
| current_ood | 357 | 32 | 285 | 0.9177 | 0.5561 | 0.6925 | 0.6171 | 0.5116 |
| simple_fusion | 409 | 51 | 233 | 0.8891 | 0.6371 | 0.7423 | 0.6735 | 0.5464 |

Yeni basit sistemin clean_v2 TP/FP/FN sonucu: 409/51/233; REVIEW=103, UNKNOWN=7, KNOWN=460.

İşlem süresi (clean_v2 görüntü başına ortalama): OOD'siz YOLO 0.0382 sn, mevcut OOD 0.2162 sn, basit birleşim 2.3858 sn. Basit sistem mevcut OOD'den yaklaşık 11 kat daha yavaştır.

## Harici UNKNOWN sonucu

| Sistem | Yanlış kabul kutusu | Yanlış kabul görüntüsü |
|---|---:|---:|
| OOD'siz YOLO | 413 | 339 |
| Mevcut OOD | 0 | 0 |
| Basit birleşim | 2 | 2 |

Harici koleksiyonun ENA24 bağımsızlığı tam doğrulanamadığı için bu bölüm kesin UNKNOWN benchmarkı olarak sunulmaz.

Basit birleşim mevcut OOD'ye göre clean_v2'de F1'i 0.6925'ten 0.7423'e ve recall'u 0.5561'den 0.6371'e yükseltti; precision 0.9177'den 0.8891'e düştü. UNKNOWN koleksiyonunda yanlış kabul 0'dan 2 kutuya çıktı. Bu nedenle ID recall/F1 açısından daha dengeli görünse de hız ve UNKNOWN güvenliği bakımından mevcut zincirden kesin olarak daha iyi değildir.

## Sonuç

Son karar: Basit sistem bilinen clean_v2 sınıflarında gereksiz retleri azaltıyor; fakat 2 UNKNOWN yanlış kabulü ve yaklaşık 11 kat daha uzun işlem süresi getiriyor. Bu nedenle mevcut kanıtla üretim sistemine geçirilmemelidir. Üretim davranışı değiştirilmemiştir; eşikler test sonuçlarına göre optimize edilmemiştir.

## Komut

```powershell
python scripts/compare_simple_fusion.py `
  --test-root <eski-proje>\data\prepared\v0.3_multispecies_demo_clean_v2 `
  --unknown-manifest <eski-proje>\outputs\model_b_ood\real_ood_v1_20261102\manifest.csv `
  --unknown-project-root <eski-proje> `
  --output results/experiments/simple_fusion_comparison `
  --device cpu
```
