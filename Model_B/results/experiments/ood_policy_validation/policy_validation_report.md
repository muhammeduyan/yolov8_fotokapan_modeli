# Model B OOD politika validation deneyi

Bu rapor yalnızca clean_v2 `val` bölümü üzerinde yapılmış keşifsel bir karşılaştırmadır.
Üretim `src/ood` kodu, model ağırlıkları ve eşikler değiştirilmemiştir.

## Veri ve bağımsızlık
- Görüntü: 753 (`val`); clean_v2 `test` kullanılmadı.
- Validation görüntülerinin OOD kalibrasyon kayıtlarından tamamen bağımsız olduğu kanıtlanamadı.
- Bağımsız, etiketli UNKNOWN tür benchmarkı bulunmadı; UNKNOWN reddetme başarısı iddia edilmemelidir.

## Politikalar
`current_frozen` mevcut davranıştır. Diğerleri yalnızca kayıtlı kararları sonradan filtreleyen deneysel politikalardır.
Hiçbiri `src/ood` içine bağlanmadı.

| Politika | TP | FP | FN | Precision | Recall | F1 | mAP50 | mAP50-95 | Baseline TP adayı ret |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_yolo | 933 | 204 | 400 | 0.8206 | 0.6999 | 0.7555 | 0.7192 | 0.5504 | None |
| current_frozen | 682 | 52 | 651 | 0.9292 | 0.5116 | 0.6599 | 0.5718 | 0.4580 | 269 |
| e3_species_080 | 691 | 60 | 642 | 0.9201 | 0.5184 | 0.6631 | 0.5764 | 0.4606 | 262 |
| e3_species_085 | 688 | 58 | 645 | 0.9223 | 0.5161 | 0.6619 | 0.5766 | 0.4591 | 264 |
| high_conf_knownness_rescue | 699 | 53 | 634 | 0.9295 | 0.5244 | 0.6705 | 0.5833 | 0.4655 | 251 |
| wild_goat_high_conf_rescue | 693 | 52 | 640 | 0.9302 | 0.5199 | 0.6670 | 0.5768 | 0.4625 | 258 |
| e2_veto_relaxed | 706 | 58 | 627 | 0.9241 | 0.5296 | 0.6733 | 0.5887 | 0.4683 | 245 |

## Yorum sınırı
Validation sonuçları bilinen sınıflardaki ret eğilimini gösterir; bağımsız UNKNOWN verisi olmadığından yanlış kabul maliyeti ve OOD reddetme başarısı doğrulanmış sayılmaz.
Bir politika ancak ayrı geliştirme verisinde önceden tanımlanıp bağımsız UNKNOWN benchmarkında tekrar doğrulandıktan sonra üretim adayı olabilir.
