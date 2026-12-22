# Model B - Genel Sonuçlar

## 1. Model B test veri seti (378 görüntü)

| Metrik | OOD kapalı | OOD açık |
|---|---:|---:|
| Precision | 0.8228 | 0.9134 |
| Recall | 0.7305 | 0.6246 |
| F1 | 0.7739 | 0.7419 |
| mAP50 | 0.6317 | 0.6191 |
| mAP50-95 | 0.4573 | 0.4722 |
| TP | 469 | 401 |
| FP | 101 | 38 |
| FN | 173 | 241 |

## 2. Model A test veri seti (300 görüntü)

| Metrik | OOD kapalı | OOD açık |
|---|---:|---:|
| Precision | 0.8920 | 0.9627 |
| Recall | 0.8578 | 0.8149 |
| F1 | 0.8746 | 0.8826 |
| mAP50 | 0.7642 | 0.7816 |
| mAP50-95 | 0.6069 | 0.6249 |
| TP | 380 | 361 |
| FP | 46 | 14 |
| FN | 63 | 82 |

## 3. Bilinmeyen hayvan testi (420 görüntü)

| Ölçüm | Sonuç |
|---|---:|
| Toplam görüntü | 420 |
| YOLO tespit sayısı | 413 |
| KNOWN | 2 |
| REVIEW | 66 |
| UNKNOWN | 345 |

## Notlar

- Model A test veri setinde de Model B'nin eğitilmiş YOLO modeli kullanılmıştır.
- Model A test veri seti yalnızca yaban domuzu içerdiğinden, iki veri setinin mAP sonuçları doğrudan aynı görev gibi karşılaştırılmamalıdır.
- KNOWN, REVIEW ve UNKNOWN sayıları görüntü değil, tespit kutusu bazındadır.
- OOD açık değerlendirmesinde yalnızca KNOWN kararları kabul edilmiştir.
