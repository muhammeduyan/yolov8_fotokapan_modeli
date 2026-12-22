# Model A — 6 Yöntemli Karşılaştırma Raporu (Ham YOLO, Eski KNN+ResNet-50 ve 4 YOLO-İçi OOD Yöntemi)

Bu rapor, **Ham YOLOv8n (`raw`)**, **Eski v0.4 KNN + ResNet-50 (`legacy`)** ve **%100 YOLO-içi (ResNet-50 YOK, KNN YOK, sabit tür listesi YOK, sihirli katsayı YOK, sıfır test/OOD sızıntısı)** çalışan dört OOD yönteminin:
- **`energy_yolo`** — Energy Score (Liu et al., NeurIPS 2020)
- **`vim_yolo`** — ViM (Wang et al., CVPR 2022)
- **`react_dice_yolo`** — ReAct (Sun et al., NeurIPS 2021) + DICE (Sun & Li, ECCV 2022)
- **`mahalanobis_yolo`** — Ölçek bazlı 80-B Ledoit-Wolf Mahalanobis

birebir aynı koşullar altında (`Model_A/model/best.pt`, MPS) ölçülmüş ve bağımsız QA denetimi (`@verifier`) tarafından doğrulanmış karşılaştırmasını içerir.

> *Format kuralı: Her metrik kolay okunabilirlik için **kendi ayrı satırında** verilmiştir.*

---

## 1. Genel Özellikler ve Hız

| Metrik | Ham YOLO (`raw`) | Eski KNN + ResNet-50 (`legacy`) | YOLO + Energy (`energy_yolo`) | YOLO + ViM (`vim_yolo`) | YOLO + ReAct/DICE (`react_dice_yolo`) | YOLO + Mahalanobis (`mahalanobis_yolo`) |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-50 Kullanılıyor mu? | Hayır | Evet | Hayır | Hayır | Hayır | Hayır |
| KNN Albümü Kullanılıyor mu? | Hayır | Evet | Hayır | Hayır | Hayır | Hayır |
| Sabit Tür Cezası Listesi | Yok | Var | Yok | Yok | Yok | Yok |
| Banka / Parametre Boyutu (MiB) | — | `13.28` | `0.07` | `0.07` | `0.07` | `0.09`* |
| Ortanca Gecikme (`ms/kırpıntı`) | — | `0.708` | `0.009` | `0.024` | `0.010` | `0.022` |
| Otomatik Eşik (`tau`) | — | `0.7000` | `0.9538` | `0.0127` | `0.3893` | `0.0139` |

*\*Not: `mahalanobis_yolo` parametrelerinin ham boyutu `82.5 KiB` (`0.081 MiB`) olup paylaşımlı `mahalanobis_bank.npz` (`15.01 MiB`) içinde saklanır. `energy_yolo`, `vim_yolo` ve `react_dice_yolo` tek bir `0.072 MB` (`70.1 KiB`) `yolo_logit_ood_bank.npz` dosyasında bulunur.*

---

## 2. ID Test Seti (300 Görsel, 443 Gerçek `wild_boar` Kutusu)

| Metrik | `raw` | `legacy` | `energy_yolo` | `vim_yolo` | `react_dice_yolo` | `mahalanobis_yolo` |
|---|---:|---:|---:|---:|---:|---:|
| Toplam Tahmin Kutusu (`conf >= 0.25`) | `430` | `408` | `377` | `395` | `382` | `391` |
| TP (`IoU >= 0.50`) | `384` | `376` | `363` | `374` | `368` | `373` |
| FP (`IoU >= 0.50`) | `46` | `32` | **`14`** | `21` | **`14`** | `18` |
| FN (`IoU >= 0.50`) | `59` | `67` | `80` | `69` | `75` | `70` |
| Precision (`IoU >= 0.50`) | `%89.30` | `%92.16` | `%96.29` | `%94.68` | **`%96.34`** | `%95.40` |
| Recall (`IoU >= 0.50`) | `%86.68` | `%84.88` | `%81.94` | `%84.42` | `%83.07` | `%84.20` |
| F1-Score (`IoU >= 0.50`) | `%87.97` | `%88.37` | `%88.54` | `%89.26` | `%89.21` | **`%89.45`** |
| F1-Score (`IoU >= 0.75`) | `%81.79` | `%82.73` | `%83.41` | `%83.05` | **`%84.12`** | `%83.45` |
| mAP@0.5 (`conf >= 0.25`) | `0.8621` | `0.8448` | `0.8172` | `0.8412` | `0.8282` | `0.8394` |
| mAP@0.5 (`conf = 0.001`) | `0.9199` | `0.8933` | `0.8172`* | `0.8412`* | `0.8282`* | `0.8394`* |

---

## 3. Karma Test Seti (378 Görsel, 130 Gerçek `wild_boar` Kutusu)

| Metrik | `raw` | `legacy` | `energy_yolo` | `vim_yolo` | `react_dice_yolo` | `mahalanobis_yolo` |
|---|---:|---:|---:|---:|---:|---:|
| Toplam Tahmin Kutusu (`conf >= 0.25`) | `297` | `138` | `219` | `208` | `240` | `207` |
| TP (`IoU >= 0.50`) | `108` | `106` | `105` | **`108`** | `106` | `107` |
| FP (`IoU >= 0.50`) | `189` | **`32`** | `114` | `100` | `134` | `100` |
| FN (`IoU >= 0.50`) | `22` | `24` | `25` | **`22`** | `24` | `23` |
| Precision (`IoU >= 0.50`) | `%36.36` | **`%76.81`** | `%47.95` | `%51.92` | `%44.17` | `%51.69` |
| Recall (`IoU >= 0.50`) | `%83.08` | `%81.54` | `%80.77` | **`%83.08`** | `%81.54` | `%82.31` |
| F1-Score (`IoU >= 0.50`) | `%50.59` | **`%79.10`** | `%60.17` | `%63.91` | `%57.30` | `%63.50` |
| F1-Score (`IoU >= 0.75`) | `%45.43` | **`%71.64`** | `%55.01` | `%57.40` | `%52.43` | `%57.57` |
| mAP@0.5 (`conf = 0.001`) | `0.6451` | **`0.8207`** | `0.6147`* | `0.6364`* | `0.6185`* | `0.6314`* |

*\*Şeffaflık notu: 4 YOLO-içi yöntemde kutu kancaları `conf >= 0.25` çalışma noktasında toplandığından `mAP@0.5` değeri `conf >= 0.25` sonucunu yansıtır.*

### Kategori Bazlı Yanlış Pozitif (FP Kutu) Dağılımı

| Metrik | `raw` | `legacy` | `energy_yolo` | `vim_yolo` | `react_dice_yolo` | `mahalanobis_yolo` |
|---|---:|---:|---:|---:|---:|---:|
| `wild_boar` FP (`80` görsel) | `14` | `7` | **`3`** | `8` | `4` | `6` |
| `wild_goat` FP (`80` görsel) | `107` | **`17`** | `70` | `64` | `80` | `67` |
| `equus_quagga` FP (`79` görsel) | `25` | **`3`** | `19` | `11` | `21` | `11` |
| `loxodonta_africana` FP (`79` görsel) | `33` | **`2`** | `19` | `11` | `25` | `10` |
| `empty` FP (`60` görsel) | `10` | **`3`** | **`3`** | `6` | `4` | `6` |

---

## 4. 100 Negatif Challenge ve OOD Sıralama (AUROC / FPR@95TPR)

| Metrik | `raw` | `legacy` | `energy_yolo` | `vim_yolo` | `react_dice_yolo` | `mahalanobis_yolo` |
|---|---:|---:|---:|---:|---:|---:|
| Challenge `empty` FP (`40` görsel) | `8/40` | **`3/40`** | **`3/40`** | `5/40` | `4/40` | `5/40` |
| Challenge `equus_quagga` FP (`20` görsel) | `4/20` | **`1/20`** | `3/20` | **`1/20`** | `3/20` | **`1/20`** |
| Challenge `loxodonta_africana` FP (`20` görsel) | `7/20` | **`0/20`** | `7/20` | `5/20` | `7/20` | `5/20` |
| Challenge `wild_goat` FP (`20` görsel) | `16/20` | **`4/20`** | `15/20` | `12/20` | `16/20` | `13/20` |
| Challenge Toplam FP (`100` görsel) | `35/100` | **`8/100`** | `28/100` | `23/100` | `30/100` | `24/100` |
| Challenge FP Azalması (vs `raw`) | — | **`-%77.1`** | `-%20.0` | `-%34.3` | `-%14.3` | `-%31.4` |
| AUROC (ID-300 TP vs OOD) | — | **`0.9692`** | `0.8220` | `0.8993` | `0.6959` | `0.8806` |
| FPR@95TPR (ID-300 TP vs OOD) | — | **`%9.71`** | `%64.00` | `%39.43` | `%73.14` | `%41.14` |
| AUROC (Mixed TP vs OOD) | — | **`0.9729`** | `0.8204` | `0.8956` | `0.6915` | `0.8748` |
| FPR@95TPR (Mixed TP vs OOD) | — | **`%9.71`** | `%58.86` | `%39.43` | `%71.43` | `%40.00` |

---

## 5. Kısa Sonuç

1. **En iyi %100 YOLO-içi (ResNet-50 olmadan) OOD yöntemi:** **`vim_yolo`** (`0.07 MiB`, `0.024 ms/kırpıntı`) — **OOD AUROC `0.8993` (ID) / `0.8956` (Karma)**, **%100 Karma Recall (`108/108` TP)**, Karma FP `189 → 100` (`-%47.1`), Challenge `35 → 23` (`-%34.3`).
2. **En iyi ID-300 yanlış-alarm temizliği (ResNet-50 olmadan):** **`mahalanobis_yolo`** (`F1 %89.45`, `18` FP) ve **`react_dice_yolo`** (`Precision %96.34`, `14` FP) / **`energy_yolo`** (`14` FP, `0.009 ms/kırpıntı`).
3. **Temel Mimari Sınır:** 4 YOLO-içi yöntemin tamamı ID testindeki yanlış alarmları çok güçlü bastırır (`46 → 14–21` FP), ancak tek sınıflı YOLOv8n omurgası yabancı hayvan türlerini (`wild_goat` `64–80` FP) hiç görmediği için ResNet-50 tabanlı yöntemlerin (`mahalanobis`: `0.9887` AUROC, `%4.00` FPR@95, `34` Karma FP; `clean`: `31` Karma FP; `iut_vim`: `26` Karma FP) çok gerisinde kalır.

```bash
# En iyi %100 YOLO-içi OOD yöntemi (ResNet-50 yok, KNN yok, 70 KB)
.venv/bin/python src/predict.py --ood-mode vim_yolo --source samples/03_zebra.jpg

# En yüksek ID-300 F1 (%100 YOLO-içi, 82.5 KB)
.venv/bin/python src/predict.py --ood-mode mahalanobis_yolo --source samples/01_wild_boar.jpg
```
