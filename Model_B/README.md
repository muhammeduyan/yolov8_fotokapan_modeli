# Model B

Model B, fotokapan görüntülerindeki dört sınıfı YOLOv8n ile tespit eder. OOD açıkken her YOLO kutusu BioCLIP embedding, KNN/reference bank ve SpeciesNet çıktılarıyla mevcut Simple Fusion kurallarından geçirilir.

Model A bu klasörün dışındadır ve bu çalışma kapsamında değiştirilmez. Model B'nin eğitim, tahmin ve değerlendirme giriş noktaları `src/` altındadır.

## Bileşenler

- YOLOv8n: görüntü ve bounding-box tespiti
- BioCLIP: kutu embedding'i
- KNN/reference bank: bilinen sınıf benzerliği
- SpeciesNet: ikinci tür görüşü
- Simple Fusion: mevcut eşik ve karar mekanizması

Karar algoritması `src/ood.py` içindedir. Model ve OOD varlıkları `models/` altında tutulur.

## Kurulum

Komutları `Model_B/` klasöründen çalıştırın:

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-ood.txt
```

Torch ve torchvision sürümleri, kullanılacak CPU/CUDA kurulumuyla uyumlu seçilmelidir. SpeciesNet runtime'ı için `models/ood/e5b_v1/vendor/` altındaki frozen bağımlılıklar kullanılır.

## Kullanım

OOD kapalı tahmin:

```powershell
python -m src.predict C:\path\to\image.jpg --device cpu
python -m src.predict C:\path\to\image_folder --device cpu
```

Simple Fusion OOD tahmini:

```powershell
python -m src.predict C:\path\to\image.jpg --ood --ood-mode simple --device cpu
python -m src.predict C:\path\to\image_folder --ood --ood-mode simple --device cpu
```

Değerlendirme ve eğitim giriş noktaları:

```powershell
python -m src.evaluate --model b --data C:\path\to\data.yaml --device cpu
python scripts/final_dataset_comparison.py --help
python -m src.train --help
```

## OOD kararları

`src/ood.py` içindeki mevcut Simple Fusion algoritması ve eşikleri korunmuştur:

- `KNOWN`: kanıt yeterince güçlü ve çelişki yoksa
- `UNKNOWN`: KNN kanıtı zayıf ve SpeciesNet katalog dışı türü güçlü destekliyorsa
- `REVIEW`: kanıt yetersiz veya çelişkiliyse
- Tespit olmayan görüntüler `NO_DETECTION` olarak kaydedilir; otomatik olarak `UNKNOWN` yapılmaz

OOD çıktıları varsayılan olarak `outputs/` altında oluşturulur. Bu klasör üretilmiş çalışma çıktısıdır ve GitHub commit kapsamına alınmaz.

## Korunan değerlendirmeler

`results/experiments/` altında, yeniden üretim için yararlı özet raporlar ve metrikler tutulur:

- `final_dataset_comparison/`
- `knn_bank_analysis/`
- `ood_comparison_clean_v2/`
- `ood_policy_validation/`
- `ood_unknown_evaluation/`
- `simple_fusion_comparison/`
- `clean_v2_local/`

Görüntü çıktıları, ham prediction klasörleri ve yerel mutlak yollar içeren ayrıntılı manifestler commit kapsamına alınmaz.

## Kontrol

```powershell
python -m compileall -q src scripts
```

Bu kontrol eğitim başlatmaz ve model ağırlıklarını değiştirmez.
