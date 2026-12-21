# Model B OOD Hata Analizi

Bu analiz clean_v2 test setindeki aynı girdilerle, mevcut YOLO + OOD kodu çalıştırılarak üretildi. Eşikler değiştirilmedi; test kümesi kalibrasyon amacıyla kullanılmadı.

## Özet

- Baseline ile IoU 0.50'de eşleşen doğru tespit: 469
- OOD ile IoU 0.50'de eşleşen doğru tespit: 357
- Aggregate TP farkı (469 - 357): 112
- Baseline doğru aday olup OOD tarafından reddedilen kutu: 116
- Reddedilmiş baseline adayının ground-truth kutusunun OOD tarafından başka kabul edilmiş kutuyla geri kazanıldığı durumlar: 2

131 sayısı geniş geometrik kontrolde, sınıfı aynı olan ve IoU 0.50 üzerinde bulunan ancak UNKNOWN/REVIEW kalan adayları ifade eder. Birden fazla kutu veya greedy eşleştirme nedeniyle bunun yalnızca 116'sı one-to-one baseline TP'sidir; kalan 15 aday baseline FP/çakışan adaydır. Baseline TP olarak reddedilen 116 adayın 2'sinin ground-truth kutusu başka kabul edilmiş OOD kutusuyla yeniden eşleşmiştir. Bu nedenle aggregate TP farkı 112, ground-truth kimliği düzeyindeki açık baseline eşleşmesi farkı 114 olarak görülür.

## Sınıf bazında gereksiz ret

| Sınıf | Baseline TP | OOD ile reddedilen doğru tespit | OOD ile reddedilen yanlış tespit | KNOWN | REVIEW | UNKNOWN |
|---|---:|---:|---:|---:|---:|---:|
| `wild_boar` | 106 | 7 | 10 | 104 | 14 | 3 |
| `wild_goat` | 175 | 83 | 43 | 103 | 125 | 1 |
| `equus_quagga` | 99 | 15 | 8 | 88 | 21 | 2 |
| `loxodonta_africana` | 89 | 11 | 5 | 94 | 15 | 1 |

En fazla gereksiz ret `wild_goat` sınıfında oluştu: 83 doğru baseline tespiti
OOD tarafından kabul edilmedi. Bu, 116 doğru baseline aday reddinin yaklaşık
%71.6'sıdır.

## Reddetme aşamaları

- E3: 175
- B: 7

Yalnızca baseline'te IoU 0.50 ile doğru eşleşmiş ve OOD tarafından reddedilmiş
116 aday incelendiğinde:

- E3'te kalan `REVIEW`: 115
- B aşamasında `UNKNOWN`: 1

Bu 115 E3/REVIEW adayının 58'i başlangıçta B=`REVIEW` olup SpeciesNet ile
doğrulanamadı; 57'si B veya E2 aşamasında REVIEW'e dönüp E3 tarafından korundu.
E4 bu örneklerin çoğunda `no_full_outside_species_evidence` nedeniyle REVIEW'i
değiştirmedi. E4'ün KNN mesafesi veya gate knownness koşulu yalnızca az sayıdaki
örnekte doğrudan etkili oldu.

## Skor yorumu

Kayıtlı ara skorlar KNN distance/margin, learned gate knownness/safety ve SpeciesNet skorudur. BioCLIP ham embedding vektörleri bu karşılaştırma çıktılarında saklanmadığı için ham embedding dağılımı ayrıca hesaplanamaz; KNN uzaklığı BioCLIP özelliklerinin OOD kararındaki ölçülebilir temsilidir.

En sık nedenler:

- no_full_outside_species_evidence: 145
- E2_preserved_not_original_B_REVIEW: 97
- original_B_REVIEW_not_confirmed: 85
- outside_species_confidence_too_low: 27
- E3_non_REVIEW_preserved: 7
- gate_knownness_too_high: 2
- KNN_too_close_to_known_bank: 1

Detaylar `rejection_analysis.csv`, sınıf özeti `class_rejection_summary.csv`, aşama özeti `decision_stage_summary.csv` ve skor özeti `rejection_score_summary.json` dosyalarındadır.

Bu sonuçlar eşik değiştirmek için kullanılmamalıdır. İyileştirme önerileri ayrı bir validation setinde sınanmalıdır; clean_v2 test seti yalnızca raporlama için kullanıldı.
