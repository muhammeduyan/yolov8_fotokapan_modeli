# Model B — OOD'siz / OOD'li Karşılaştırma

Bu rapor Model B'nin aynı YOLOv8n ağırlığıyla iki çalışma biçimini karşılaştırır:

- **OOD'siz:** YOLO tespitleri doğrudan kabul edilir.
- **OOD'li:** Aynı YOLO tespitleri BioCLIP, KNN/reference bank, learned gate,
  SpeciesNet ve E2–E5-B karar zincirinden geçirilir. Yalnızca nihai `KNOWN`
  kararları kabul edilmiş tespit olarak sayılır.

## Veri

Clean_v2 test seti harici yerel projeden yalnızca okunarak kullanıldı. GitHub'a
kopyalanmadı ve değiştirilmedi.

- 378 test görüntüsü
- 642 gerçek (ground-truth) kutu
- 60 boş görüntü
- Dört sınıf: `wild_boar`, `wild_goat`, `equus_quagga`, `loxodonta_africana`

## Değerlendirme yöntemi

Her iki modda da aynı YOLO ayarları kullanıldı: confidence `0.25`, detector NMS
IoU `0.70`, `imgsz=640`, `max_det=300`. TP/FP/FN eşleştirmesi sınıf bilgisi
korunarak görüntü içinde confidence sırasıyla yapıldı.

Karşılaştırma IoU eşikleri `0.50` ve `0.75` için ayrı yapıldı. Özel mAP hesabında
IoU eşikleri `0.50, 0.55, ..., 0.95` ve 101 noktalı precision-recall alanı
kullanıldı. OOD'nin ayrıca kalibre edilmiş bir confidence skoru olmadığı için
OOD kabul edilen kutuların sıralama skoru olarak yine YOLO detector confidence
kullanıldı. Bu nedenle aşağıdaki **özel mAP**, Ultralytics'in önceki standart
değeriyle aynı metrik gibi yorumlanmamalıdır.

Önceki standart Ultralytics clean_v2 sonucu ayrıca korunmaktadır:

- Precision: `0.89796`
- Recall: `0.76525`
- mAP50: `0.75356`
- mAP50-95: `0.58369`

## Genel sonuçlar

| Sistem | IoU | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| OOD'siz YOLO | 0.50 | 469 | 102 | 173 | 0.8214 | 0.7305 | 0.7733 |
| YOLO + OOD | 0.50 | 357 | 32 | 285 | 0.9177 | 0.5561 | 0.6925 |
| OOD'siz YOLO | 0.75 | 394 | 177 | 248 | 0.6900 | 0.6137 | 0.6496 |
| YOLO + OOD | 0.75 | 329 | 60 | 313 | 0.8458 | 0.5125 | 0.6382 |

Özel karşılaştırılabilir mAP sonuçları:

| Sistem | Özel mAP50 | Özel mAP50-95 |
|---|---:|---:|
| OOD'siz YOLO | 0.7379 | 0.5822 |
| YOLO + OOD | 0.6171 | 0.5116 |

OOD, IoU 0.50'de FP sayısını `102`'den `32`'ye düşürdü; ancak TP sayısı
`469`'dan `357`'ye düştü. Bu test setinde OOD daha seçici davranıyor, fakat bilinen
sınıflardaki bazı doğru YOLO tespitlerini reddediyor.

## Sınıf bazında IoU 0.50

| Sınıf | Sistem | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| wild_boar | OOD'siz | 106 | 15 | 24 | 0.8760 | 0.8154 | 0.8446 |
| wild_boar | OOD'li | 99 | 5 | 31 | 0.9519 | 0.7615 | 0.8462 |
| wild_goat | OOD'siz | 175 | 54 | 98 | 0.7642 | 0.6410 | 0.6972 |
| wild_goat | OOD'li | 93 | 10 | 180 | 0.9029 | 0.3407 | 0.4947 |
| equus_quagga | OOD'siz | 99 | 12 | 30 | 0.8919 | 0.7674 | 0.8250 |
| equus_quagga | OOD'li | 86 | 2 | 43 | 0.9773 | 0.6667 | 0.7926 |
| loxodonta_africana | OOD'siz | 89 | 21 | 21 | 0.8091 | 0.8091 | 0.8091 |
| loxodonta_africana | OOD'li | 79 | 15 | 31 | 0.8404 | 0.7182 | 0.7745 |

## OOD kararları

Toplam 571 YOLO tespiti OOD zincirine gönderildi:

- `KNOWN`: 389
- `REVIEW`: 175
- `UNKNOWN`: 7

Bilinen sınıf ground-truth kutusuyla IoU 0.50'de örtüşen ancak `UNKNOWN` veya
`REVIEW` olarak bırakılan doğru aday sayısı: **131**. Bu raporda bunlar yanlış
ret olarak değerlendirilir. `UNKNOWN` ve `REVIEW` kabul edilmiş hayvan tespiti
sayılmaz.

- OOD nedeniyle kaybedilen doğru tespitler: 112
- IoU 0.50 FP azalması: 70
- OOD'siz ortalama görüntü süresi: 0.0382 saniye
- OOD'li ortalama görüntü süresi: 0.2162 saniye

Boş 60 görüntüde:

- OOD'siz yanlış alarm: 2 kutu / 2 görüntü
- OOD sonrası kabul edilmiş yanlış alarm: 0 kutu
- Bu iki ham tespit `UNKNOWN` olarak reddedildi.

## UNKNOWN veri seti

Eski projede `wild_boar_v0.2_negative` adlı 100 görüntülük bir challenge seti
bulundu. Ancak bunun 40 görüntüsü boş, 20'si zebra, 20'si Afrika fili ve 20'si
yaban keçisidir. Bu üç hayvan Model B'nin bilinen sınıflarıdır. Ayrıca setin
eğitim/kalibrasyon verileriyle tamamen bağımsız olduğu doğrulanamadı.

Bu nedenle gerçek bağımsız UNKNOWN tür benchmarkı olarak kullanılmadı ve UNKNOWN
başarı oranı uydurulmadı. Bağımsız, eğitim ve kalibrasyon verilerinden ayrılmış
bilinmeyen tür veri seti şu anda eksiktir.

## Dosyalar

- `comparison_metrics.json`: tüm genel, sınıf ve OOD sonuçları.
- `comparison_table.csv`: genel karşılaştırma tablosu.
- `comparison_per_class.csv`: sınıf ve IoU bazında sonuçlar.
- `comparison_images.csv`: görüntü bazında tespit, karar ve süre bilgisi.
- `comparison_metrics.png`: OOD'siz/OOD'li metrik grafiği.

Karşılaştırmayı yeniden çalıştırmak için Model_B klasöründen:

```powershell
python scripts/compare_ood.py `
  --data-root "C:\path\to\clean_v2" `
  --output results/experiments/ood_comparison_clean_v2 `
  --device cuda
```
