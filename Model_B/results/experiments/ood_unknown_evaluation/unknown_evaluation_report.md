# Model B harici UNKNOWN değerlendirmesi

Bu çalışma Model_B içine görüntü kopyalamadan, eski yerel projedeki manifest ve görüntü yollarını okuyarak yapılmıştır.
Kaynak koleksiyon dört Model B sınıfı dışındaki yedi türden 420 görüntü içerir; ancak ENA24 kaynak satırlarında kamera/sekans/tarih bilgisi olmadığı için sonuçlar bağımsız benchmark olarak sunulamaz.

## Tür ve kaynak sayıları

| Tür | Kaynak | Görüntü |
|---|---|---:|
| american_black_bear | ENA24 | 60 |
| gray_fox | ENA24 | 60 |
| red_fox | ENA24 | 60 |
| white_tailed_deer | ENA24 | 60 |
| collared_peccary | WCS | 60 |
| puma | WCS | 60 |
| white_lipped_peccary | WCS | 60 |

## Sonuçlar

| Sistem/politika | Kabul edilen kutu | Kabul edilen görüntü | Yanlış kabul kutu oranı | Yanlış kabul görüntü oranı | UNKNOWN reddetme görüntü oranı |
|---|---:|---:|---:|---:|---:|
| baseline_yolo | 413 | 339 | 0.9833 | 0.8071 | 0.1929 |
| current_frozen | 0 | 0 | 0.0000 | 0.0000 | 1.0000 |
| high_conf_knownness_rescue | 19 | 19 | 0.0452 | 0.0452 | 0.9548 |
| e2_veto_relaxed | 0 | 0 | 0.0000 | 0.0000 | 1.0000 |

## Yorum

OOD'siz YOLO'nun kabul ettiği her Model B sınıfı kutu bu koleksiyonun UNKNOWN değerlendirmesinde yanlış kabul adayıdır.
`current_frozen` gerçek OOD kararlarını kullanır. `high_conf_knownness_rescue` ve `e2_veto_relaxed` yalnızca ayrı deneysel sonradan kabul politikalarıdır; `src/ood` runtime'ına bağlanmamıştır.
Bağımsızlık tam doğrulanamadığı için bu sayılar yalnızca harici tanı sonucu olarak raporlanmalı; UNKNOWN performansının kesin kanıtı olarak kullanılmamalıdır.

## Tekrar üretim

```powershell
python scripts/evaluate_external_unknown.py `
  --manifest <eski-proje>\outputs\model_b_ood\real_ood_v1_20261102\manifest.csv `
  --project-root <eski-proje> `
  --output results/experiments/ood_unknown_evaluation `
  --device cpu
```
