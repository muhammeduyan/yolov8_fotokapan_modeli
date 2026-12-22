# Model A Tek Başına Mahalanobis OOD Karşılaştırma Raporu

Bu rapor, **KNN albümü, arka plan bankası, sabit tür listesi ve sihirli katsayı olmadan** çalışan iki sade **Ledoit-Wolf Shrinkage Mahalanobis** yönteminin:
1. **`mahalanobis`**: Tek sınıflı ResNet-50 Mahalanobis (yalnızca tek bir `(mu_boar, prec_boar)` Gauss dağılımı — **KNN yok, BG bankası yok, logit hilesi yok**),
2. **`mahalanobis_yolo`**: %100 YOLO-içi ölçek bazlı `3 × 80-B` Mahalanobis (`Detect.cv3[s][-1]` — **ResNet-50 yok, KNN yok**, yalnızca **`82.5 KiB`** parametre),

**Ham YOLOv8n (`raw`)**, **Eski v0.4 KNN (`legacy`)** ve **İlkeli Conformal IUT-3 (`clean`)** ile birebir aynı koşullar altında (`Model_A/model/best.pt`, MPS) ölçülmüş doğrulanmış karşılaştırmasını sunar.

> *Tüm sonuçlar `Model_A/scripts/evaluate_comparison.py` (`Model_A/outputs/mahalanobis_comparison.json`) ile üretilmiş ve bağımsız QA denetimi (`@verifier`) tarafından doğrulanmıştır. `Model_A/model/mahalanobis_bank.npz` yalnızca `v0.3_wild_boar_closeup/{images,labels}/{train,val}` verilerinden üretilmiştir (`n_test_imgs = 0`, `U_tr`/`U_bg` KNN bankaları yoktur, sıfır test/OOD sızıntısı).*

---

## 1. Hızlı Özet (Tek Bakışta)

| Yöntem | Ne Kullanır? | Parametre Boyutu | Hız (ortanca `ms/kırpıntı`) | Eşik (`tau`) | Öne Çıkan Güçlü Yön |
|---|---|---:|---:|---:|---|
| `raw` | Sadece YOLOv8n | — | — | — | Maksimum Recall (`%86.68` ID / `%83.08` Karma), çok yüksek OOD FP (`189`) |
| `legacy` | YOLOv8n + ResNet-50 + KNN + BG + sabit tür ID | `13.28 MiB` | `0.718 ms` | `0.7000` | Sabit fil/yırtıcı listesi sayesinde `8/100` Challenge |
| `clean` | YOLOv8n + ResNet-50 + 3-Hip. Conformal IUT-3 | `42.08 MiB` | `1.549 ms` | `0.0167` | İlkeli, düşük `wild_goat` FP (`10`), dengeli Precision/Recall |
| **`mahalanobis`** | **YOLOv8n + ResNet-50 + 1 Gauss (`mu, prec`)** | **`15.01 MiB`** | **`0.188 ms`** | `0.0313` | **EN İYİ AUROC (`0.9887` / `0.9859`) & EN İYİ FPR@95 (`%4.00` — 2.4× daha iyi!)** |
| **`mahalanobis_yolo`** | **Sadece YOLOv8n (`3 × 80-B` cv3 Gauss)** | **`0.081 MiB`*** | **`0.022 ms`** | `0.0139` | **EN İYİ ID-300 FP (`18`), Precision (`%95.40`) ve F1 (`%89.45`)!** |

*\*Not: `mahalanobis_yolo` kendi `3 × 80×80` hassasiyet matrisleriyle yalnızca **`82.5 KiB` (`0.081 MiB`)** yer kaplar; mevcut `mahalanobis_bank.npz` dosyası (`15.01 MiB`) iki yöntemi tek dosyada taşır.*

---

## 2. Ana Karşılaştırma Tabloları

### A. ID Test Seti (300 Görsel, 443 GT `wild_boar` Kutusu)

| Metrik | `raw` | `legacy` (`0.7000`) | `clean` (`0.0167`) | **`mahalanobis` (`0.0313`)** | **`mahalanobis_yolo` (`0.0139`)** |
|---|---:|---:|---:|---:|---:|
| **Tahmin (`conf >= 0.25`)** | `430` | `408` | `398` | `414` | **`391`** |
| **TP (`IoU >= 0.50`)** | `384` | `376` | `368` | `374` | `373` |
| **FP (`IoU >= 0.50`)** | `46` | `32` | `30` | `40` | **`18` (`-%60.9`!)** |
| **Precision (`IoU >= 0.50`)** | `%89.30` | `%92.16` | `%92.46` | `%90.34` | **`%95.40`** |
| **Recall (`IoU >= 0.50`)** | `%86.68` | `%84.88` | `%83.07` | `%84.42` | `%84.20` |
| **F1-Score (`IoU >= 0.50`)** | `%87.97` | `%88.37` | `%87.51` | `%87.28` | **`%89.45`** |
| **F1-Score (`IoU >= 0.75`)** | `%81.79` | `%82.73` | `%82.05` | `%81.91` | **`%83.45`** |
| **mAP@0.5 (`conf >= 0.25`)** | `0.8621` | `0.8448` | `0.8277` | **`0.8404`** | `0.8394` |
| **mAP@0.5 (`conf = 0.001`)** | `0.9199` | `0.8933` | `0.8720` | **`0.8935`** | `0.8394`* |
| **mAP@0.5:0.95 (`conf = 0.001`)** | `0.7456` | `0.7288` | `0.7136` | **`0.7311`** | `0.6969` |

### B. Karma Test Seti (378 Görsel, 130 GT `wild_boar` Kutusu)

| Metrik | `raw` | `legacy` (`0.7000`) | `clean` (`0.0167`) | **`mahalanobis` (`0.0313`)** | **`mahalanobis_yolo` (`0.0139`)** |
|---|---:|---:|---:|---:|---:|
| **Tahmin (`conf >= 0.25`)** | `297` | `138` | `134` | `139` | `207` |
| **TP (`IoU >= 0.50`)** | `108` | `106` | `103` | **`105`** | `107` |
| **FP (`IoU >= 0.50`)** | `189` | `32` (`-%83.1`) | `31` (`-%83.6`) | **`34` (`-%82.0`)** | `100` (`-%47.1`) |
| **Precision (`IoU >= 0.50`)** | `%36.36` | `%76.81` | `%76.87` | `%75.54` | `%51.69` |
| **Recall (`IoU >= 0.50`)** | `%83.08` | `%81.54` | `%79.23` | **`%80.77`** | `%82.31` |
| **F1-Score (`IoU >= 0.50`)** | `%50.59` | `%79.10` | `%78.03` | **`%78.07`** | `%63.50` |
| **mAP@0.5 (`conf >= 0.25`)** | `0.6246` | `0.7778` | `0.7400` | **`0.7535`** | `0.6314` |
| **mAP@0.5 (`conf = 0.001`)** | `0.6451` | `0.8207` | `0.7801` | **`0.7981`** | `0.6314`* |
| **mAP@0.5:0.95 (`conf = 0.001`)** | `0.5350` | `0.6642` | `0.6310` | **`0.6477`** | `0.5290` |

*\*Şeffaflık notu: `mahalanobis_yolo` için kanca (hook) kutuları `conf >= 0.25` çalışma noktasında çıkarıldığından `mAP@0.5 (conf=0.001)` değeri `conf >= 0.25` değerine eşittir.*

### C. Kategori Bazlı Dağılım (Tespitli Görsel / FP Kutu; `wild_boar` parantezde TP)

| Kategori | N | `raw` | `legacy` | `clean` | **`mahalanobis`** | **`mahalanobis_yolo`** |
|---|---:|---:|---:|---:|---:|---:|
| `wild_boar` | `80` | `80/14 (108)` | `79/7 (106)` | `78/9 (103)` | **`80/12 (105)`** | `80/6 (107)` |
| `wild_goat` | `80` | `66/107` | `12/17` | `9/10` | **`9/11` (`-%89.7`)** | `53/67` |
| `equus_quagga` | `79` | `21/25` | `3/3` | `4/4` | **`4/5` (`-%80.0`)** | `10/11` |
| `loxodonta_africana` | `79` | `28/33` | `2/2` *(sabit ID)* | `4/4` | **`4/4` (`-%87.9`)** | `8/10` |
| `empty` | `60` | `8/10` | `3/3` | `4/4` | **`2/2` (EN İYİ)** | `5/6` |

### D. 100 Negatif Challenge & OOD Sıralama (AUROC / FPR@95TPR)

| Tür / Metrik | `raw` | `legacy` | `clean` | **`mahalanobis`** | **`mahalanobis_yolo`** |
|---|---:|---:|---:|---:|---:|
| `empty` (`40`) | `8/40` | `3/40` | `4/40` | **`2/40` (`%5.0`)** | `5/40` (`%12.5`) |
| `equus_quagga` (`20`) | `4/20` | `1/20` | `2/20` | `2/20` (`%10.0`) | **`1/20` (`%5.0`)** |
| `loxodonta_africana` (`20`) | `7/20` | `0/20` *(sabit ID)* | `3/20` | `4/20` (`%20.0`) | `5/20` (`%25.0`) |
| `wild_goat` (`20`) | `16/20` | `4/20` | `2/20` | **`2/20` (`%10.0`)** | `13/20` (`%65.0`) |
| **Challenge Toplam (`100`)** | `35/100` | `8/100 (-77.1%)` | `11/100 (-68.6%)` | **`10/100 (-71.4%)`** | `24/100 (-31.4%)` |
| **AUROC (ID-300 TP vs OOD)** | — | `0.9692` | `0.9826` | **`0.9887` (EN İYİ)** | `0.8806` |
| **FPR@95TPR (ID-300 TP vs OOD)** | — | `%9.71` | `%9.71` | **`%4.00` (2.4× İYİ!)** | `%41.14` |
| **AUROC (Mixed TP vs OOD)** | — | `0.9729` | `0.9850` | **`0.9859` (EN İYİ)** | `0.8748` |
| **FPR@95TPR (Mixed TP vs OOD)** | — | `%9.71` | `%9.71` | **`%4.00` (2.4× İYİ!)** | `%40.00` |
| `AUROC vs wild_goat` | — | `0.9634` | `0.9894` | `0.9879` | `0.8686` |
| `AUROC vs equus_quagga` | — | `0.9919` | `0.9741` | `0.9776` | `0.8833` |
| `AUROC vs loxodonta_africana` | — | `0.9905` | `0.9868` | `0.9882` | `0.8642` |
| `AUROC vs empty` | — | `0.9694` | `0.9593` | **`0.9778`** | `0.9551` |

### E. 5 Örnek Görsel Sonuçları
- **`mahalanobis` (`tau=0.0313`):** `01_wild_boar` onaylandı (`0.1178`), `02_same_goat` elendi (`0.0017`), `03_zebra` elendi (`0.0002`), `04_elephant` kutu 0 geçti (`0.0776`) / kutu 1 elendi (`0.0035`), `05_empty` ham tespitsiz (`0`).
- **`mahalanobis_yolo` (`tau=0.0139`):** `01_wild_boar` onaylandı (`0.9169`), `02_same_goat` geçti (`0.0710`), `03_zebra` elendi (`0.0057`), `04_elephant` 2 kutu geçti (`0.4620`, `0.0287`), `05_empty` ham tespitsiz (`0`).

---

## 3. Teknik Doğrulama Özeti

- **Pozitif tanımlı (PD) hassasiyet matrisleri:**
  - `prec_boar` `(2048×2048 f32)`: `min_eig = 7.2197`, `max_eig = 353.373,18` (`lam_boar = 0.00901`).
  - `yolo_prec_s{0,1,2}` `(80×80 f32)`: `min_eig = 320.90 / 134.93 / 237.14`.
- **Kesin çapa (anchor) eşleşmesi:** `YoloDetectFeatureHook` çalışma zamanında Ultralytics `AutoBackend` üzerinde 5 örnek görselin tamamında **`0.00e+00`** hata ile birebir eşleşmiştir.
- **Sıfır KNN & sıfır sabit kural:** `mahalanobis_bank.npz` içinde `U_tr`, `U_bg`, `prec_bg`, `mu_bg` veya test/challenge anahtarları bulunmaz; `mahalanobis_yolo` modunda ResNet-50 omurgası hiç yüklenmez.
- **Birim testler:** `33/33 PASS`.

---

## 4. Sade Öneri

- **Tek, en sade ve en güçlü OOD filtresi:**
  ```bash
  .venv/bin/python src/predict.py --ood-mode mahalanobis --source samples/02_same_goat.jpg
  ```
  *(Yalnızca tek bir Ledoit-Wolf Gauss matrisi! KNN yok, BG bankası yok, sabit tür listesi yok, sihirli ağırlık yok; **en iyi AUROC `0.9887`**, **en iyi FPR@95 `%4.00`**, `0.188 ms/kırpıntı`!)*
- **ResNet-50 olmadan en hızlı ID yanlış-alarm temizliği:**
  ```bash
  .venv/bin/python src/predict.py --ood-mode mahalanobis_yolo --source samples/01_wild_boar.jpg
  ```
  *(Sadece **`82.5 KiB`** ve **`0.022 ms/kırpıntı`**, ID-300'de **`18` FP / `%95.40` Precision / `%89.45` F1**; ancak `wild_goat` gibi yakın yabancı türler için ResNet-50 gerekir.)*
