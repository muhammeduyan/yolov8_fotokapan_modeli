# Model A ViM (Virtual-logit Matching) Karşılaştırma Raporu

Bu rapor, **ViM (Wang et al., CVPR 2022)** ve türevlerinin (`vim`, `vim_react`, `vim_vanilla`, `iut_vim`), **Ham YOLOv8n (`raw`)**, **Eski v0.4 KNN (`legacy`)** ve **İlkeli Conformal IUT-3 (`clean`)** yöntemleriyle birebir aynı koşullarda (`Model_A/model/best.pt`, aynı ResNet-50 kırpıntıları, MPS) ölçülmüş doğrulanmış karşılaştırmasını içerir.

> *Tüm sonuçlar `Model_A/scripts/evaluate_comparison.py` (`Model_A/outputs/vim_comparison.json`) ile üretilmiş ve bağımsız QA denetimi (`@verifier`) tarafından doğrulanmıştır. `vim_bank.npz` ve `clean_bank.npz` yalnızca `v0.3_wild_boar_closeup/{images,labels}/{train,val}` verilerinden üretilmiştir (sıfır test/OOD sızıntısı, sıfır sabit tür listesi, sıfır sihirli katsayı).*

---

## 1. Yöntem Özeti ve Banka Boyutları

| Yöntem | Banka | Boyut (MiB) | Ortanca Gecikme (`ms/kırpıntı`) | Eşik (`tau`) | Açıklama |
|---|---|---:|---:|---:|---|
| `raw` | — | — | — | — | OOD filtresiz ham YOLOv8n (`conf >= 0.25`) |
| `legacy` | `knn_bank.npz` | `13.28` | `0.694` | `0.7000` | Eski v0.4 (sabit yırtıcı/fil ID listeleri + elle ayarlı katsayılar) |
| `clean` | `clean_bank.npz` | `42.08` | `1.424` | `0.0167` | 3-Hipotezli Conformal IUT-3 (`min(p_open, p_fg, p_sem)`, Bonferroni `α/3`) |
| **`iut_vim`** | `clean_bank.npz` + `vim_bank.npz` | `42.40` | `1.779` | `0.0167` | **Hibrit IUT-3:** `p_sem` yerine Boar-Targeted `p_vim` (Bonferroni `α/3`) |
| `vim` | `vim_bank.npz` | **`0.32`** | **`0.210`** | `0.0009` | Tekil Boar-Targeted ViM (`D=16`, `α=0.8113`, `T=1.0`, Val p05) |
| `vim_react` | `vim_bank.npz` | **`0.32`** | `0.218` | `0.0026` | Boar-Targeted ViM + ReAct (`p=95`, `c=0.4143`, `α_react=0.4364`) |
| `vim_vanilla` | `vim_bank.npz` | **`0.32`** | **`0.208`** | `-1.0162` | Standart ImageNet-1000 Wang et al. ViM ablasyonu (enerji − sanal logit) |

### ViM Matematiksel Doğrulaması (Wang et al., CVPR 2022)
- **Köken (Origin) özdeşliği:** `u = -pinv(W_fc) @ b_fc`, `||W_fc(x - u) - (W_fc x + b_fc)||_∞ = 2.75e-14`.
- **Asal alt-uzay (`D=16`):** `||P @ P^T - I||_∞ = 1.94e-8`, `||P_react @ P_react^T - I||_∞ = 5.49e-9`.
- **Sanal logit ölçeği (`α`):** Temiz eğitim setinde `α = sum(max_c l_c) / sum(r)` (`0.8113`; ReAct `0.4364`).
- **Dosya boyutu avantajı:** Tekil `vim_bank.npz` (`0.333 MB` / `0.32 MiB`), `clean_bank.npz` dosyasından **132×**, `knn_bank.npz` dosyasından **42×** daha küçüktür ve **6.8×** daha hızlı çalışır (`0.210 ms/kırpıntı`).

---

## 2. ID Test Seti (300 Görsel, 443 GT `wild_boar` Kutusu)

| Metrik | `raw` | `legacy` | `clean` | **`iut_vim`** | `vim` | `vim_react` | `vim_vanilla` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Tahmin (`conf >= 0.25`)** | `430` | `408` | `398` | **`396`** | `369` | `365` | `422` |
| **TP (`IoU >= 0.50`)** | `384` | `376` | `368` | **`368`** | `337` | `330` | `381` |
| **FP (`IoU >= 0.50`)** | `46` | `32` | `30` | **`28`** | `32` | `35` | `41` |
| **Precision (`IoU >= 0.50`)** | `%89.30` | `%92.16` | `%92.46` | **`%92.93`** | `%91.33` | `%90.41` | `%90.28` |
| **Recall (`IoU >= 0.50`)** | `%86.68` | `%84.88` | `%83.07` | **`%83.07`** | `%76.07` | `%74.49` | `%86.00` |
| **F1-Score (`IoU >= 0.50`)** | `%87.97` | `%88.37` | `%87.51` | **`%87.72`** | `%83.00` | `%81.68` | `%88.09` |
| **F1-Score (`IoU >= 0.75`)** | `%81.79` | `%82.73` | `%82.05` | **`%82.24`** | `%79.06` | `%77.97` | `%82.08` |
| **mAP@0.5 (`conf >= 0.25`)** | `0.8621` | `0.8448` | `0.8277` | **`0.8278`** | `0.7575` | `0.7414` | `0.8555` |
| **mAP@0.5 (`conf = 0.001`)** | `0.9199` | `0.8933` | `0.8720` | **`0.8732`** | `0.8007` | `0.7856` | `0.9130` |
| **mAP@0.5:0.95 (`conf = 0.001`)** | `0.7456` | `0.7288` | `0.7136` | **`0.7138`** | `0.6626` | `0.6516` | `0.7408` |

---

## 3. Karma Test Seti (378 Görsel, 130 GT `wild_boar` Kutusu)

| Metrik | `raw` | `legacy` | `clean` | **`iut_vim`** | `vim` | `vim_react` | `vim_vanilla` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Tahmin (`conf >= 0.25`)** | `297` | `138` | `134` | **`126`** | `230` | `265` | `236` |
| **TP (`IoU >= 0.50`)** | `108` | `106` | `103` | **`100`** | `89` | `88` | `107` |
| **FP (`IoU >= 0.50`)** | `189` | `32` | `31` | **`26` (`-%86.2`)** | `141` | `177` | `129` |
| **Precision (`IoU >= 0.50`)** | `%36.36` | `%76.81` | `%76.87` | **`%79.37`** | `%38.70` | `%33.21` | `%45.34` |
| **Recall (`IoU >= 0.50`)** | `%83.08` | `%81.54` | `%79.23` | **`%76.92`** | `%68.46` | `%67.69` | `%82.31` |
| **F1-Score (`IoU >= 0.50`)** | `%50.59` | `%79.10` | `%78.03` | **`%78.13`** | `%49.44` | `%44.56` | `%58.47` |
| **F1-Score (`IoU >= 0.75`)** | `%45.43` | `%71.64` | `%70.45` | **`%71.09`** | `%46.11` | `%41.52` | `%52.46` |
| **mAP@0.5 (`conf >= 0.25`)** | `0.6246` | `0.7778` | `0.7400` | **`0.7297`** | `0.5578` | `0.5269` | `0.6514` |
| **mAP@0.5 (`conf = 0.001`)** | `0.6451` | `0.8207` | `0.7801` | **`0.7723`** | `0.5809` | `0.5439` | `0.6807` |
| **mAP@0.5:0.95 (`conf = 0.001`)** | `0.5350` | `0.6642` | `0.6310` | **`0.6283`** | `0.4945` | `0.4636` | `0.5596` |

### Kategori Bazlı Dağılım (Tespitli Görsel / FP Kutu; `wild_boar` parantez içinde TP)

| Kategori | N | `raw` | `legacy` | `clean` | **`iut_vim`** | `vim` | `vim_react` | `vim_vanilla` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wild_boar` | `80` | `80/14 (108)` | `79/7 (106)` | `78/9 (103)` | **`78/7 (100)`** | `75/11 (89)` | `71/10 (88)` | `80/12 (107)` |
| `wild_goat` | `80` | `66/107` | `12/17` | `9/10` | **`9/10`** | `55/86` | `65/106` | `49/72` |
| `equus_quagga` | `79` | `21/25` | `3/3` | `4/4` | **`4/4`** | `17/17` | `21/25` | `17/18` |
| `loxodonta_africana` | `79` | `28/33` | `2/2` *(sabit ID)* | `4/4` | **`3/3`** | `20/24` | `24/28` | `21/24` |
| `empty` | `60` | `8/10` | `3/3` | `4/4` | **`2/2`** | `3/3` | `7/8` | `3/3` |

---

## 4. 100 Negatif Challenge & Kırpıntı Düzeyi OOD Sıralama (AUROC / FPR@95TPR)

| Tür / Metrik | `raw` | `legacy` | `clean` | **`iut_vim`** | `vim` | `vim_react` | `vim_vanilla` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `empty` (`40`) | `8/40` | `3/40` | `4/40` | **`2/40`** | `3/40` | `7/40` | `3/40` |
| `equus_quagga` (`20`) | `4/20` | `1/20` | `2/20` | **`2/20`** | `4/20` | `4/20` | `4/20` |
| `loxodonta_africana` (`20`) | `7/20` | `0/20` *(sabit ID)* | `3/20` | **`3/20`** | `4/20` | `5/20` | `4/20` |
| `wild_goat` (`20`) | `16/20` | `4/20` | `2/20` | **`2/20`** | `16/20` | `16/20` | `15/20` |
| **Challenge Toplam (`100`)** | `35/100` | `8/100 (-77.1%)` | `11/100 (-68.6%)` | **`9/100 (-74.3%)`** | `27/100 (-22.9%)` | `32/100 (-8.6%)` | `26/100 (-25.7%)` |
| **AUROC (ID-300 TP vs OOD)** | — | `0.9692` | `0.9826` | **`0.9827`** | `0.7092` | `0.4892` | `0.9034` |
| **FPR@95TPR (ID-300 TP vs OOD)** | — | `%9.71` | `%9.71` | **`%9.71`** | `%77.14` | `%100.00` | `%39.43` |
| **AUROC (Mixed TP vs OOD)** | — | `0.9729` | **`0.9850`** | `0.9779` | `0.7307` | `0.5166` | `0.8898` |
| **FPR@95TPR (Mixed TP vs OOD)** | — | `%9.71` | **`%9.71`** | `%18.29` | `%80.00` | `%100.00` | `%44.00` |
| `AUROC vs wild_goat` | — | `0.9634` | **`0.9894`** | `0.9810` | `0.7045` | `0.4625` | `0.9230` |
| `AUROC vs equus_quagga` | — | `0.9919` | `0.9741` | `0.9687` | `0.7844` | `0.6500` | `0.8363` |
| `AUROC vs loxodonta_africana` | — | `0.9905` | **`0.9868`** | `0.9790` | `0.7278` | `0.5247` | `0.8011` |
| `AUROC vs empty` | — | `0.9694` | `0.9593` | `0.9634` | `0.8861` | `0.7343` | `0.9620` |

### 5 Örnek Görsel Özeti
- **`vim` (`tau=0.0009`):** `01_wild_boar` onaylandı (`0.2756`), ancak zayıf IR domuz logitlerinin eşiği `0.0009`'a çekmesi nedeniyle `02_same_goat` (`0.0011`), `03_zebra` (`0.0016`) ve `04_elephant` (`0.0269`, `0.0011`) eşiği geçti; `05_empty` ham tespitsiz (`0`).
- **`iut_vim` (`tau=0.0167`):** `01_wild_boar` onaylandı (`0.1044`), `02_same_goat` elendi (`0.0002`), `03_zebra` elendi (`0.0000`), `04_elephant` kutu 0 geçti (`0.0466`) / kutu 1 elendi (`0.0029`), `05_empty` ham tespitsiz (`0`).

---

## 5. Temel Bulgular ve Kullanım Önerisi

1. **Tekil ViM (`vim`, `vim_react`, `vim_vanilla`) fotokapan hayvan OOD'sinde tek başına yetersizdir:** `0.32 MiB` boyut ve `0.21 ms/kırpıntı` hızla olağanüstü hafif olsa da, dondurulmuş ResNet-50 üzerinde ham öznitelik alt-uzayı (`D=16`) IR/renk/ölçek gürültüsüyle çakıştığından `wild_goat`/`equus_quagga`/`loxodonta_africana` üzerinde yüksek FP üretir (`vim` 141 FP, `vim_vanilla` 129 FP). ReAct kırpması (`c=0.4143`) performansı belirgin biçimde düşürmüştür (`177 FP`, AUROC `0.5166`).
2. **Hibrit `iut_vim` en düşük FP ve en yüksek Precision sonucunu elde etti:** Conformal IUT-3 içinde `p_sem` yerine Boar-Targeted `p_vim` kullanmak, **7 yöntem arasında en düşük FP'yi ve en yüksek Precision'ı** verdi:
   - ID-300: **FP `28`** (`legacy 32`, `clean 30`), **Precision `%92.93`**, **AUROC `0.9827`**.
   - Karma-378: **FP `26`** (`-%86.2` vs ham `189`, `-%18.8` vs `legacy 32`, `-%16.1` vs `clean 31`), **Precision `%79.37`**, `empty` **`2` FP**.
   - Challenge-100: **`9/100` (`-%74.3`)** — sabit fil/yırtıcı ID'si olmadan `legacy` (`8/100`) ile yalnızca 1 görsel farkla başa baş (`wild_goat 2/20`, `empty 2/40`).
3. **Ne zaman hangisi seçilmeli?**
   - **En yüksek Precision / en az yanlış alarm:** `python src/predict.py --ood-mode iut_vim`
   - **En dengeli Recall + Mixed AUROC (varsayılan):** `python src/predict.py --ood-mode clean` (`Mixed Recall %79.23`, `Mixed AUROC 0.9850`)
   - **Ultra hafif / hızlı boş-sahne eleme:** `python src/predict.py --ood-mode vim` (`0.32 MiB`, `0.21 ms/kırpıntı`)
