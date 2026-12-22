# Model A Test Karşılaştırma Raporu (Ham YOLOv8n vs. Eski v0.4 KNN vs. Yeni İlkeli IUT-3)

Bu rapor, **Ham Model A (OOD filtresiz YOLOv8n)**, **Eski v0.4 KNN Filtreli Model A (`knn_bank.npz`, sabit tür ceza listesi + elle ayarlı katsayılar)** ve **Yeni İlkeli Model A (`clean_bank.npz`, `clean_conformal_iut_v3` — 3-Hipotezli Conformal Kesişim-Birleşim Testi + Bonferroni FWER `α/3`)** sürümlerinin **300 görsellik ID test seti**, **378 görsellik karma test seti** ve **100 görsellik negatif challenge** üzerindeki birebir aynı koşullar altında (aynı `Model_A/model/best.pt` ve aynı ResNet-50 kırpıntılarıyla) ölçülmüş karşılaştırmalı sonuçlarını içerir.

> *Doğrulama notu: `Model_A/scripts/evaluate_comparison.py` ile mevcut `Model_A/model/best.pt` üzerinden canlı hesaplanan tüm metrikler bağımsız QA denetimiyle (`@verifier`) birebir doğrulanmıştır. (Eski `knn_bank.npz` içindeki önbellek `chal_fnames` listesinin önceki bir YOLO kontrol noktasından kalması nedeniyle 100 negatif challenge ve toplam kutu sayıları güncel `best.pt` üzerinde yeniden üretilmiştir; `TP` sayıları ve kategori bazlı tespitli görsel sayıları önceki raporla birebir örtüşmektedir.)*

---

## 1. Test Kurulumu ve Yeni Banka Denetimi

| Parametre | Değer |
|---|---|
| **ID Test Veri Seti** | `v0.3_wild_boar_closeup/images/test` (`300` görsel, **`443`** GT `wild_boar` kutusu) |
| **Karma Test Veri Seti** | `/Users/muhammed/Desktop/test` (`378` görsel, **`130`** GT `wild_boar` kutusu) |
| **Negatif Challenge Seti** | `Model_A/model/benchmark_manifest.csv` (`100` görsel → `/Users/muhammed/Desktop/test` canlı eşleşme) |
| **Dedektör Modeli** | `Model_A/model/best.pt` (YOLOv8n) |
| **Eski Banka (Karşılaştırma)** | `Model_A/model/knn_bank.npz` (`1.811` ham domuz kutusu, `1.738` BG yaması, `140-B PCA`, `tau = 0.7000`) |
| **Yeni Temiz Banka (Varsayılan)** | `Model_A/model/clean_bank.npz` (`clean_conformal_iut_v3`, **`1.713` temiz domuz kutusu**, `1.810` train BG yaması, `472` ayrık val BG yaması, `k = 10`, `T = 1.00`, `n_test_imgs = 0`) |
| **Yeni Varsayılan Eşik (`tau`)** | **`0.0167`** (teorik **Bonferroni FWER**: `α / 3 = 0.05 / 3`; val/test/OOD üzerinde ayarlama yok). Referans `val p05` eşiği: `0.0092` |
| **Çalışma Noktası / Standart mAP** | Kutu metrikleri `conf >= 0.25`; standart `mAP@0.5` ve `mAP@0.5:0.95` ise `conf = 0.001` |
| **Donanım / Cihaz** | Apple Silicon **`mps`** |

### Temizlik, Alt-Uzay ve Sıfır Sızıntı Özeti (`clean_bank.npz`)

- **Sıfır Sızıntı:** `Model_A/scripts/build_clean_bank.py` yalnızca `v0.3_wild_boar_closeup/{images,labels}/{train,val}` verilerini okur; `images/test`, `labels/test`, `/Users/muhammed/Desktop/test` veya `benchmark_manifest.csv` hiç okunmaz (`s_te`, `s_ch`, `chal_*` alanları bankada bulunmaz).
- **Veri Temizliği (`1.811 → 1.713` temiz kutu, `98` elendi — bazı filtreler örtüşür):**
  - `1` doğrulanmış etiket hatası (`WB_c47296e670a6.jpg#0`, karaca)
  - `3` tarih/saat bandı kırpıntısı, `23` aşırı küçük kutu, `2` aşırı parlak, `12` aşırı karanlık, `46` düşük kontrast/düz yama, `21` LOIO arka plan bulaşmış kutu
- **Sabit Tür Cezası & Sihirli Katsayı Yok:** Eski v0.4'teki sabit ImageNet yırtıcı/fil ID listesi (`[101, 269..275, 294..297, 385, 386]`), elle ayarlı katsayılar (`-0.35`, `-1.90`, `+0.22`, `-0.08`, `+0.80`), sürü ve kenar-kırpıntı kuralları tamamen kaldırılmıştır.
- **Alt-Uzay Aşırı Uyum (Overfitting) Düzeltmesi:**
  - Eski `PCA-U (d=140)`: `tr = 0.267`, `va = 0.363` (`+%35.7` boşluk), `bg = 0.359`, `AUROC = 0.5349`
  - Yeni `PCA-R (d=8)`: `tr = 6.997`, `va = 7.863` (`+%12.4` boşluk), `bg = 12.945`, `AUROC = 0.8684`
  - Ledoit-Wolf shrinkage hassasiyet matrisleri (`lam_boar = 0.00901`, `lam_bg = 0.00646`) kesin pozitif tanımlıdır (negatif özdeğer yok).
- **Eğitim/Doğrulama/BG Diagnostikleri (`@tau = 0.0167`):** `train_cv` TPR **`%95.50`** | `val` TPR **`%93.65`** (IR `%94.16` / Renkli `%92.77`) | `tr_bg` reddi **`%100.00`** | görülmemiş `val_bg` AUROC **`0.9973`**, reddi **`%98.73`** | `syn_open_997` reddi **`%100.00`** | `syn_hard_997` reddi **`%99.80`**.

---

## 2. Ana Karşılaştırma Tablosu (ID Test Seti — 300 Görsel, 443 GT Kutusu)

| Metrik | Ham Model A | Eski v0.4 KNN (`tau=0.7000`) | **Yeni İlkeli IUT-3 Bonf (`tau=0.0167`)** | Ref: IUT-3 Val-p05 (`tau=0.0092`) |
|---|---:|---:|---:|---:|
| **Toplam Tahmin Kutusu (`conf >= 0.25`)** | `430` | `408` | **`398`** | `409` |
| **True Positives (TP, `IoU >= 0.50`)** | `384` | `376` | **`368`** | `375` |
| **False Positives (FP, `IoU >= 0.50`)** | `46` | `32` | **`30`** | `34` |
| **False Negatives (FN, `IoU >= 0.50`)** | `59` | `67` | **`75`** | `68` |
| **Precision (`IoU >= 0.50`)** | `0.893023` (`%89.30`) | `0.921569` (`%92.16`) | **`0.924623` (`%92.46`)** | `0.916870` (`%91.69`) |
| **Recall (`IoU >= 0.50`)** | `0.866817` (`%86.68`) | `0.848758` (`%84.88`) | **`0.830700` (`%83.07`)** | `0.846501` (`%84.65`) |
| **F1-Score (`IoU >= 0.50`)** | `0.879725` (`%87.97`) | `0.883666` (`%88.37`) | **`0.875149` (`%87.51`)** | `0.880282` (`%88.03`) |
| **Precision (`IoU >= 0.75`)** | `0.830233` (`%83.02`) | `0.862745` (`%86.27`) | **`0.866834` (`%86.68`)** | `0.855746` (`%85.57`) |
| **Recall (`IoU >= 0.75`)** | `0.805869` (`%80.59`) | `0.794582` (`%79.46`) | **`0.778781` (`%77.88`)** | `0.790068` (`%79.01`) |
| **F1-Score (`IoU >= 0.75`)** | `0.817869` (`%81.79`) | `0.827262` (`%82.73`) | **`0.820452` (`%82.05`)** | `0.821596` (`%82.16`) |
| **mAP@0.5 (`conf >= 0.25`)** | `0.862086` | `0.844808` | **`0.827725`** | `0.843186` |
| **mAP@0.5 (`conf = 0.001` standart YOLO)** | `0.919872` | `0.893285` | **`0.872036`** | `0.893191` |
| **mAP@0.5:0.95 (`conf = 0.001` standart YOLO)** | `0.745601` | `0.728837` | **`0.713596`** | `0.726552` |

---

## 3. Ana Karşılaştırma Tablosu (Karma Test Seti — 378 Görsel, 130 GT `wild_boar` Kutusu)

> Test seti: `/Users/muhammed/Desktop/test` (`80` `wild_boar` + `80` `wild_goat` + `79` `equus_quagga` + `79` `loxodonta_africana` + `60` `empty`; toplam `130` GT `wild_boar` kutusu).

| Metrik | Ham Model A | Eski v0.4 KNN (`tau=0.7000`) | **Yeni İlkeli IUT-3 Bonf (`tau=0.0167`)** | Ref: IUT-3 Val-p05 (`tau=0.0092`) |
|---|---:|---:|---:|---:|
| **Toplam Tahmin Kutusu (`conf >= 0.25`)** | `297` | `138` | **`134`** | `158` |
| **True Positives (TP, `IoU >= 0.50`)** | `108` | `106` | **`103`** | `107` |
| **False Positives (FP, `IoU >= 0.50`)** | `189` | `32` (`-%83.07`) | **`31` (`-%83.60`)** | `51` (`-%73.02`) |
| **False Negatives (FN, `IoU >= 0.50`)** | `22` | `24` | **`27`** | `23` |
| **Precision (`IoU >= 0.50`)** | `0.363636` (`%36.36`) | `0.768116` (`%76.81`) | **`0.768657` (`%76.87`)** | `0.677215` (`%67.72`) |
| **Recall (`IoU >= 0.50`)** | `0.830769` (`%83.08`) | `0.815385` (`%81.54`) | **`0.792308` (`%79.23`)** | `0.823077` (`%82.31`) |
| **F1-Score (`IoU >= 0.50`)** | `0.505855` (`%50.59`) | `0.791045` (`%79.10`) | **`0.780303` (`%78.03`)** | `0.743056` (`%74.31`) |
| **Precision (`IoU >= 0.75`)** | `0.326599` (`%32.66`) | `0.695652` (`%69.57`) | **`0.694030` (`%69.40`)** | `0.613924` (`%61.39`) |
| **Recall (`IoU >= 0.75`)** | `0.746154` (`%74.62`) | `0.738462` (`%73.85`) | **`0.715385` (`%71.54`)** | `0.746154` (`%74.62`) |
| **F1-Score (`IoU >= 0.75`)** | `0.454333` (`%45.43`) | `0.716418` (`%71.64`) | **`0.704545` (`%70.45`)** | `0.673611` (`%67.36`) |
| **mAP@0.5 (`conf >= 0.25`)** | `0.624558` | `0.777764` | **`0.740022`** | `0.755041` |
| **mAP@0.5 (`conf = 0.001` standart YOLO)** | `0.645101` | `0.820697` | **`0.780140`** | `0.793778` |
| **mAP@0.5:0.95 (`conf = 0.001` standart YOLO)** | `0.535021` | `0.664185` | **`0.631043`** | `0.641671` |

### Kategori Bazlı Dağılım (378 Görsel, `conf >= 0.25`)

| Kategori | Görsel | Ham Model A (Görsel / FP) | Eski v0.4 KNN (Görsel / FP) | **Yeni İlkeli IUT-3 Bonf (Görsel / FP)** | Ref: Val-p05 (Görsel / FP) |
|---|---:|---:|---:|---:|---:|
| `wild_boar` | `80` | `80` / `14` (`108` TP) | `79` / `7` (`106` TP) | **`78` / `9` (`103` TP)** | `80` / `10` (`107` TP) |
| `wild_goat` | `80` | `66` / `107` | `12` / `17` | **`9` / `10` (`-%41.2` vs eski)** | `15` / `19` |
| `equus_quagga` | `79` | `21` / `25` | `3` / `3` | **`4` / `4`** | `8` / `9` |
| `loxodonta_africana` | `79` | `28` / `33` | `2` / `2` *(sabit fil ID'leri)* | **`4` / `4`** | `8` / `8` |
| `empty` | `60` | `8` / `10` | `3` / `3` | **`4` / `4`** | `5` / `5` |
| **Toplam** | **`378`** | `203` / `189` (`108` TP) | `99` / `32` (`106` TP) | **`99` / `31` (`103` TP)** | `116` / `51` (`107` TP) |

---

## 4. 100 Negatif Challenge Testi ve Kırpıntı Başına Gecikme

> *Tüm yöntemler `Model_A/model/benchmark_manifest.csv` dosyasındaki 100 görselin güncel `Model_A/model/best.pt` çıktıları üzerinde canlı çalıştırılarak ölçülmüştür (FP görsel / toplam görsel).*

| Tür | Görsel | Ham Model A (FP) | Eski v0.4 KNN (`0.7000`) | **Yeni İlkeli IUT-3 Bonf (`0.0167`)** | Ref: Val-p05 (`0.0092`) |
|---|---:|---:|---:|---:|---:|
| `empty` | `40` | `8/40` (`%20.0`) | `3/40` (`%7.5`) | **`4/40` (`%10.0`)** | `5/40` (`%12.5`) |
| `equus_quagga` | `20` | `4/20` (`%20.0`) | `1/20` (`%5.0`) | **`2/20` (`%10.0`)** | `2/20` (`%10.0`) |
| `loxodonta_africana` | `20` | `7/20` (`%35.0`) | `0/20` (`%0.0`) *(sabit ID)* | **`3/20` (`%15.0`)** | `5/20` (`%25.0`) |
| `wild_goat` | `20` | `16/20` (`%80.0`) | `4/20` (`%20.0`) | **`2/20` (`%10.0`, `-%50` vs eski)** | `4/20` (`%20.0`) |
| **Toplam** | **`100`** | `35/100` (`%35.0`) | `8/100` (`%8.0`, `-%77.1`) | **`11/100` (`%11.0`, `-%68.6`)** | `16/100` (`%16.0`, `-%54.3`) |

| Gecikme (tekil kırpıntı OOD puanlama) | Eski v0.4 KNN | **Yeni İlkeli IUT-3 Bonf** |
|---|---:|---:|
| Ortalama (`mean`) | `0.717 ms` | **`1.505 ms`** |
| Ortanca (`median`) | `0.696 ms` | **`1.439 ms`** |
| `p95` | `0.828 ms` | **`1.813 ms`** |

---

## 5. Kısa Değerlendirme (Kazanımlar vs. Ödünleşimler)

- **Eski v0.4'e Göre Kazanımlar:**
  - Sabit yırtıcı/fil ID listeleri, elle ayarlı sihirli katsayılar, basamak bonusları, sürü/kenar hileleri ve test/OOD sızıntısı tamamen ortadan kaldırılmıştır; eşik doğrudan teorik Bonferroni FWER (`α / 3 = 0.0167`) ile belirlenir.
  - **ID Test Seti (300 görsel):** FP `32 → 30` düşmüş, Precision `0.50`'de `%92.16 → %92.46` ve `0.75`'te `%86.27 → %86.68` yükselmiştir.
  - **Karma Test Seti (378 görsel):** Toplam FP `32 → 31` (`-%83.60` vs ham `189`), Precision `%76.81 → %76.87`, en zor yabancı tür olan **`wild_goat`** üzerinde FP `17 → 10` (`-%41.2` vs eski; Challenge'da `4/20 → 2/20`, `-%50`) gerilemiştir.
- **Şeffaf Ödünleşimler (Sabit Fil/Yırtıcı ID'lerinin Kaldırılmasının Bedeli):**
  - ID-300 Recall `-1.81` puan (`%84.88 → %83.07`), F1 `-0.86` puan (`%88.37 → %87.51`), `mAP@0.5` `-0.0213` (`0.8933 → 0.8720`).
  - Karma-378 Recall `-2.31` puan (`%81.54 → %79.23`), F1 `-1.07` puan (`%79.10 → %78.03`), `mAP@0.5` `-0.0406` (`0.8207 → 0.7801`).
  - Challenge-100: `11/100` vs eski `8/100` (fark esas olarak eski modeldeki sabit fil ID'lerine karşılık `3` fil görselinden kaynaklanmaktadır).
  - Gecikme: `1.44 ms/kırpıntı` ortanca (`~695 kırpıntı/sn`, gerçek zamanlı kullanım için fazlasıyla hızlıdır).

---

## 6. Metrikler Neyi Ölçer?

| Metrik / Terim | Neyi Ölçer? |
|---|---|
| **GT (Ground-Truth) Kutusu** | Görsellerde insan tarafından doğrulanmış gerçek yaban domuzu (`wild_boar`) etiket kutularıdır. |
| **IoU (*Intersection over Union*)** | Tahmin kutusu ile gerçek (GT) kutunun örtüşme oranıdır (`IoU >= 0.50` standart, `IoU >= 0.75` sıkı konum testi). |
| **Güven Eşiği (`conf`)** | YOLO minimum güven eşiğidir (`conf >= 0.25` gerçek kullanım çalışma noktası; `conf = 0.001` standart mAP hesabı). |
| **Bonferroni Eşiği (`tau = α/3 = 0.0167`)** | 3-hipotezli Conformal Kesişim-Birleşim Testi'nde (`min(p_open, p_fg, p_sem)`) aile-içi yanlış ret oranını `α = 0.05` altında tutan teorik kabul eşiğidir. |
| **TP / FP / FN** | Doğru eşleşen tespit (TP), yanlış alarm (FP) ve kaçırılan/elenen gerçek domuz (FN). |
| **Precision / Recall / F1-Score** | Kesinlik (`TP/(TP+FP)`), duyarlılık (`TP/(TP+FN)`) ve harmonik denge (`2PR/(P+R)`). |
| **mAP@0.5 / mAP@0.5:0.95** | Tek sınıflı `wild_boar` için Precision–Recall eğrisi altındaki ortalama kesinliktir (`0.50` ve `0.50:0.95` IoU ortalaması). |
