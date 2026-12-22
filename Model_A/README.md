# Model A — Fotokapan Görüntülerinde Yaban Domuzu Tespiti ve OOD Filtreleme (`v0.4`)

Bu proje, yerel fotokapan (camera trap) görüntülerinde **yaban domuzu (`wild_boar`)** tespiti yapan ve tek sınıflı dedektörlerin yaşadığı **dağılım dışı (OOD) hayvan / kaya-ağaç arka plan yanlış alarmlarını** eğitim verisine başka hayvan sınıfı eklemeden bastıran iki aşamalı bir bilgisayarlı görü sistemidir.

- **1. Aşama (Tespit):** Yakın çekim (close-up) ve boş arka plan görselleriyle ince ayar yapılmış **YOLOv8n** (`model/best.pt`)
- **2. Aşama (Temiz Bağımsız Çift Kapılı OOD Filtresi):** **Letterbox (`+%10` bağlam payı)** + saf `2048`-D **ResNet-50** öznitelik uzayında **Kapı 1 (Saf Tek-Sınıf Domuz OOD: Deep k-NN + `%90` PCA + OAS Mahalanobis) ∧ Kapı 2 (Arka Plan L2 Lojistik Regresyon)** + ortak `val` **TPR-95 Eşikleme** (`model/knn_bank.npz`) — *sıfır hayvan kara listesi, sıfır ImageNet sınıf kuralı, sıfır elle ayarlanmış katsayı.*

---

## 1. Hızlı Kullanım

### Kurulum
```bash
git clone https://github.com/muhammeduyan/yolov8_fotokapan_modeli.git
cd yolov8_fotokapan_modeli/Model_A

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
> **Not:** Eğitilmiş model ağırlığı (`model/best.pt`, 6,2 MB) ve sıfır sızıntıyla kalibre edilmiş referans bankası (`model/knn_bank.npz`, 27 MB) repoda hazırdır. Tahmin ve demo için 4,6 GB'lık eğitim veri setini indirmeniz gerekmez.

### Demo, Tahmin ve Kalibrasyon Raporu
```bash
# 1) Hazır demo (keçi OOD testi + gerçek domuz + kalibrasyon raporu)
./run_demo.sh

# 2) Tekil görsel tahmini (ham ve OOD-filtreli çıktılar outputs/knn_predictions/ altına kaydedilir)
python src/predict.py --source samples/01_wild_boar.jpg
python src/predict.py --source samples/02_same_goat.jpg

# 3) Kalibrasyon ve otomatik öğrenilen parametre raporu
python src/predict.py --calibrate
```

### Referans Bankasını Sıfırdan Üretme ve Yeniden Eğitim (Harici Veri Seti ile)
4,6 GB boyutundaki `v0.3_wild_boar_closeup` veri seti GitHub boyut limitleri nedeniyle depoya dahil edilmemiştir. Veri setini bir üst klasöre (`../v0.3_wild_boar_closeup/`) yerleştirip hem referans bankasını hem modeli sıfırdan yeniden üretebilirsiniz:

```bash
# Referans bankasını (knn_bank.npz) deterministik olarak (seed=42) sıfırdan üret:
python src/build_bank.py --data ../v0.3_wild_boar_closeup

# YOLOv8n modelini ince ayar yap:
python src/train.py --data ../v0.3_wild_boar_closeup/data.yaml --epochs 8 --freeze 10 --lr0 0.0004
```

---

## 2. Modelin Gelişim Süreci (`v0.2 → v0.3 → v0.4 → Çift Kapılı Temiz OOD`)

| Aşama | Veri Seti | Eğitim / Kalibrasyon Yaklaşımı | Çözdüğü Problem |
|---|---|---|---|
| **1. Temel Model (`v0.2`)** | 1.200 train / 300 val / 300 test insan doğrulamalı yerel fotokapan görseli | `yolov8n.pt` tabanından 30 epoch | Sızıntısız (kaynak klasör + 5 sn sekans + kırpma bazlı) ilk yerel domuz dedektörü (`Test mAP@50: 0.924`). |
| **2. Yakın Çekim (`v0.3_closeup`)** | 1.200 orijinal + **600 sentetik close-up** = 1.800 train (`scripts/generate_closeup_crops.py`) | `yolov8n.pt` tabanından 60 epoch, `batch=16`, `imgsz=640` | Fotokapana çok yaklaşan veya kadrajda yarısı kalan domuzların kaçırılması önlendi (`Val mAP@50: 0.935`, `Recall: 0.893`). |
| **3. Arka Plan İnce Ayarı (`v0.4`) ★ Final** | 1.800 görsel + **250 boş kaya/ağaç/çalı arka planı** = 2.050 train (`scripts/generate_background_and_bank.py`) | `v0.3` ağırlıkları üzerine **8 epoch fine-tune**, `freeze=10`, `lr0=0.0004` | Gece görüntülerindeki yüksek dokulu taş, kaya, ağaç ve çalı yanlış alarmları azaltıldı. |
| **4. Bağımsız Çift Kapılı Temiz OOD Filtresi** | `model/knn_bank.npz` (`1.811` domuz + `1.800` `IoU=0` arka plan yaması, `src/build_bank.py`) | Letterbox (`+%10`) + saf ResNet-50: **Kapı 1** (Saf Domuz OOD) **∧** **Kapı 2** (Arka Plan L2 Lojistik) + `val` ortak TPR-95 | Hiçbir yabancı hayvan verisi veya kara liste olmadan hem arka plan hem dağılım dışı (OOD) hayvan yanlış alarmlarını bastırır. |

---

## 3. İç Mimari (İki Aşamalı Hibrit Pipeline)

```text
Fotokapan Görseli
       │
       ▼
┌────────────────────────────────────────────────────────────────┐
│  1. AŞAMA: YOLOv8n Nesne Dedektörü (model/best.pt)             │
│  • Tek sınıf: wild_boar (imgsz=640, conf=0.25)                 │
└──────────────────────────┬─────────────────────────────────────┘
                           │ (Letterbox +%10 bağlam → 224×224)
                           ▼
┌────────────────────────────────────────────────────────────────┐
│  2. AŞAMA: Saf ResNet-50 Bağımsız Çift Kapılı OOD Filtresi     │
│  (src/detector.py + model/knn_bank.npz)                        │
│                                                                │
│  • KAPI 1 (Saf Tek-Sınıf Domuz OOD — knn_bg'yi hiç görmez):    │
│    1. Domuz Bankası Deep k-NN (U_tr: 1.811×2048, k=5)          │
│    2. Otomatik PCA Alt-Uzay Artık Hatası (p=168, %90 varyans)  │
│    3. OAS Büzülmeli Mahalanobis Uzaklığı (alpha=0.0091)        │
│                                                                │
│  • KAPI 2 (Arka Plan Reddi):                                   │
│    4. Domuz vs. IoU=0 Arka Plan (U_bg: 1.800×2048) L2 Lojistik │
│                                                                │
│  • ORTAK KARAR (AND): z = min(m_ood, m_bg), val TPR-95 (0.50)  │
└──────────────────────────┬─────────────────────────────────────┘
                           │
            ┌──────────────┴──────────────┐
            ▼                             ▼
    ✅ wild_boar (Onaylandı)      🚫 OOD_suppressed (Elendi)
```

---

## 4. Performans ve Doğrulanmış Sonuçlar

| Bileşen / Ölçüm | Değer |
|---|---:|
| **OOD Otomatik Kalibrasyon Eşiği (`tau`, TPR-95)** | `0.5000` (`Val TPR: %94.97`, `Test yama TPR: %97.74`) |
| **Kaya/Ağaç Arka Plan Reddetme Oranı (`1.800` yama)** | **`%99.22`** (`1.786 / 1.800`) |
| **300 ID Test Seti (`443` GT) — Precision / Recall / F1** | **`%91.99`** / **`%85.55`** / **`%88.66`** *(Ham: `%86.88 / %86.68 / %86.78`)* |
| **300 ID Test Seti — FP / `mAP@0.5` (`conf=0.001`)** | `58 → 33` (`-%43.10`) / **`0.9187`** *(Ham: `0.9210`)* |
| **378 Karma Test Seti (`130` GT + `298` OOD/Boş) — FP** | **`205 → 32` (`-%84.39` azalma)** |
| **378 Karma Test Seti — Precision / F1 / `mAP@0.5`** | **`%76.81`** / **`%79.10`** / **`0.8153`** *(Ham: `%34.50 / %48.76 / 0.6410`)* |

Eğitim eğrileri ve karmaşıklık matrisi `results/` klasöründedir (`results.png`, `confusion_matrix_normalized.png`, `results.csv`, `args.yaml`).

> **Detaylı Test Karşılaştırma Raporu:** Hem 300 görsellik ID test seti hem 378 görsellik karma test seti üzerinde Ham Model A vs. Temiz Çift Kapılı OOD Filtreli Model A'nın tüm `TP/FP/FN`, `Precision`, `Recall`, `F1-Score`, `mAP@0.5`, `mAP@0.5:0.95` ve kategori bazlı sonuçları ile metrik sözlüğü için **[results/TEST_COMPARISON.md](results/TEST_COMPARISON.md)** dosyasına bakabilirsiniz.

---

## 5. Kullanılan Teknolojiler

| Teknoloji | Kullanım Amacı |
|---|---|
| **PyTorch (`torch`)** | Model eğitimi, tensör işlemleri ve Apple Silicon **MPS** / **CUDA** hızlandırma |
| **Ultralytics YOLOv8 (`yolov8n`)** | Tek sınıflı `wild_boar` nesne tespiti ve arka plan ince ayarı |
| **Torchvision ResNet-50** | Aday kutulardan saf `2048`-D görsel öznitelik çıkarımı (sınıf logitleri kullanılmaz) |
| **OpenCV & Pillow** | Görsel okuma, Letterbox (+%10 bağlam) kırpma, Laplacian doku filtresi ve kutu çizimi |
| **NumPy & Pandas & PyYAML** | Deep k-NN (`k=5`), SVD PCA (`%90` varyans), OAS Mahalanobis, Newton-IRLS L2 Lojistik Regresyon ve bağımsız çift kapı TPR-95 kalibrasyonu |

---

## 6. Proje Yapısı

```text
Model_A/
├── src/
│   ├── __init__.py
│   ├── detector.py                    # Letterbox + YOLO + saf ResNet-50 çift kapılı OOD motoru
│   ├── build_bank.py                  # Sıfır sızıntılı knn_bank.npz oluşturucu
│   ├── predict.py                     # Tahmin ve kalibrasyon raporu CLI aracı
│   └── train.py                       # YOLOv8n eğitim / fine-tuning betiği
├── model/
│   ├── best.pt                        # Final YOLOv8n ağırlığı (6,2 MB)
│   ├── knn_bank.npz                   # Sıfırdan üretilmiş kalibre referans bankası (27 MB)
│   └── benchmark_manifest.csv         # Negatif OOD görsel manifesti
├── results/
│   ├── TEST_COMPARISON.md             # 300 ID + 378 karma test karşılaştırma raporu & metrik sözlüğü
│   ├── results.png                    # Eğitim kayıp & metrik grafikleri
│   ├── confusion_matrix_normalized.png# Normalize karmaşıklık matrisi
│   ├── results.csv                    # Epoch bazlı sayısal metrikler
│   └── args.yaml                      # Eğitim hiperparametreleri
├── samples/                           # Hızlı test görselleri (domuz, keçi, zebra, fil, boş)
├── scripts/
│   ├── generate_closeup_crops.py      # Sentetik yakın çekim veri artırma aracı
│   └── generate_background_and_bank.py# Boş arka plan üretici
├── outputs/                           # Üretilen tahmin görselleri (.gitignore ile hariç)
├── run_demo.sh                        # Tek komutluk demo scripti
├── README.md                          # Proje dokümantasyonu
└── requirements.txt                   # Python bağımlılıkları
```


---

## Sıfır Sızıntılı Güncelleme ve 6 Yöntemli YOLO-İçi OOD Karşılaştırması

Bu güncellemede önceki `v0.4` KNN filtresinin üç temel zayıflığı giderilmiş ve ayrıca **ResNet-50 / KNN kullanmayan, %100 YOLO-içi** dört OOD yöntemi uygulanıp test edilmiştir:

- **Veri ve Alt-Uzay Temizliği:** Eğitim setindeki kirli kutular (`1.811 → 1.713` temiz kutu; doğrulanan karaca etiket hatası `WB_c47296e670a6.jpg#0`, tarih bantları, aşırı küçük/karanlık/parlak/düşük kontrast ve arka plan bulaşmış yamalar) ayıklanmıştır.
- **Sabit Kuralların ve Sızıntının Kaldırılması:** Sabit ImageNet yırtıcı/fil ceza ID listeleri, elle ayarlanmış sihirli katsayılar, sürü/kenar hileleri ve test/OOD sızıntısı tamamen kaldırılmıştır. Tüm bankalar yalnızca `v0.3_wild_boar_closeup/{images,labels}/{train,val}` verilerinden üretilmiştir (`n_test_imgs = 0`).
- **Uygulanan %100 YOLO-İçi OOD Yöntemleri (`Detect.cv3[s][-1]` 80-B başlık):** `Energy Score` (`energy_yolo`, Liu et al., NeurIPS 2020), `ViM` (`vim_yolo`, Wang et al., CVPR 2022), `ReAct + DICE` (`react_dice_yolo`, Sun et al., NeurIPS 2021 / Sun & Li, ECCV 2022) ve ölçek bazlı `Mahalanobis` (`mahalanobis_yolo`).
- **Ek İlkeli ResNet-50 Raporları:** 3-Hipotezli Conformal IUT-3 (`clean_bank.npz`), ViM ablasyonları (`vim_bank.npz`) ve tek Gausslu ResNet-50 Mahalanobis (`mahalanobis_bank.npz`) sonuçları sırasıyla [TEST_COMPARISON.md](results/TEST_COMPARISON.md), [VIM_COMPARISON.md](results/VIM_COMPARISON.md) ve [MAHALANOBIS_COMPARISON.md](results/MAHALANOBIS_COMPARISON.md) dosyalarında yer almaktadır.

### Karma-378 Karşılaştırma Tablosu (378 Görsel, 130 GT `wild_boar` Kutusu)

Ayrıntılı rapor için: [results/ALL_METHODS_COMPARISON.md](results/ALL_METHODS_COMPARISON.md)

| Metrik | Ham YOLO | Ham YOLO + KNN + ResNet-50 | Ham YOLO + Energy Score | Ham YOLO + ViM | Ham YOLO + ReAct/DICE | Ham YOLO + Mahalanobis |
|---|---:|---:|---:|---:|---:|---:|
| TP / FP / FN | `108 / 189 / 22` | `106 / 32 / 24` | `105 / 114 / 25` | `108 / 100 / 22` | `106 / 134 / 24` | `107 / 100 / 23` |
| Precision (%) | `%36.36` | **`%76.81`** | `%47.95` | `%51.92` | `%44.17` | `%51.69` |
| Recall (%) | `%83.08` | `%81.54` | `%80.77` | **`%83.08`** | `%81.54` | `%82.31` |
| F1 (%) | `%50.59` | **`%79.10`** | `%60.17` | `%63.91` | `%57.30` | `%63.50` |
| mAP50 (%) | `%64.51` | **`%82.07`** | `%61.47`* | `%63.64`* | `%61.85`* | `%63.14`* |
| mAP50–95 (%) | `%53.50` | **`%66.42`** | `%52.06`* | `%53.15`* | `%52.28`* | `%52.90`* |

*\*Not: 4 YOLO-içi yöntemde kutu kancaları `conf >= 0.25` çalışma noktasında toplandığından `mAP50` ve `mAP50–95` değerleri `conf >= 0.25` çalışma noktasını yansıtır.*

### Kısa Değerlendirme

- **%100 YOLO-İçi Yöntemler:** `energy_yolo`, `vim_yolo`, `react_dice_yolo` ve `mahalanobis_yolo` yalnızca `70–82 KiB` yer kaplar, `0.009–0.024 ms/kırpıntı` hızla çalışır ve ID test setindeki yanlış alarmları çok güçlü bastırır (`46 → 14–21` FP, Precision `%94.68–%96.34`). Aralarında genel OOD ayrımında en iyisi **`vim_yolo`** (`AUROC 0.8993` ID / `0.8956` Karma, `%100` Karma Recall, Challenge `23/100`), ID-300 F1'de en iyisi **`mahalanobis_yolo`** (`%89.45`) olmuştur.
- **Mimari Sınır:** Tek sınıflı YOLOv8n omurgası yabancı hayvan türlerini (`wild_goat` `64–80` FP) hiç görmediğinden, açık küme hayvan OOD'sini güçlü biçimde ayırt etmek için dondurulmuş ResNet-50 tabanlı ilkeli yöntemler (`clean`, `iut_vim`, `mahalanobis`) belirgin biçimde daha güçlüdür.

### Hızlı CLI Kullanımı

```bash
# Varsayılan: 3-Hipotezli Conformal IUT-3 + Bonferroni FWER (sıfır sızıntı, sıfır sabit tür listesi)
.venv/bin/python src/predict.py --ood-mode clean --source samples/02_same_goat.jpg

# Tek sınıflı ResNet-50 Mahalanobis (en iyi AUROC 0.9887 & FPR@95 %4.00, KNN yok)
.venv/bin/python src/predict.py --ood-mode mahalanobis --source samples/02_same_goat.jpg

# %100 YOLO-içi en iyi OOD yöntemi (ViM, 70 KB, ResNet-50 yok, KNN yok)
.venv/bin/python src/predict.py --ood-mode vim_yolo --source samples/03_zebra.jpg

# %100 YOLO-içi Energy / ReAct+DICE / Mahalanobis
.venv/bin/python src/predict.py --ood-mode energy_yolo --source samples/01_wild_boar.jpg
.venv/bin/python src/predict.py --ood-mode react_dice_yolo --source samples/01_wild_boar.jpg
.venv/bin/python src/predict.py --ood-mode mahalanobis_yolo --source samples/01_wild_boar.jpg

# Tüm yöntemleri aynı koşullar altında karşılaştırmalı yeniden ölç
.venv/bin/python scripts/evaluate_comparison.py --methods raw,legacy,energy_yolo,vim_yolo,react_dice_yolo,mahalanobis_yolo
```
