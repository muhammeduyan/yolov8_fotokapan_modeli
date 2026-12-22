# Model B final veri kümesi karşılaştırması

Aynı Model B YOLOv8n ağırlığı ve aynı confidence/NMS/GT eşikleri dört koşulda kullanıldı.

## Sonuçlar

| Veri | OOD | TP | FP | FN | Precision | Recall | F1 | mAP50 | mAP50-95 | sn/görüntü |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| model_a_dataset | False | 380 | 46 | 63 | 0.8920 | 0.8578 | 0.8746 | 0.7642 | 0.6069 | 0.1660 |
| model_a_dataset | True | 361 | 14 | 82 | 0.9627 | 0.8149 | 0.8826 | 0.7816 | 0.6249 | 1.0129 |
| model_b_clean_v2 | False | 469 | 101 | 173 | 0.8228 | 0.7305 | 0.7739 | 0.6317 | 0.4573 | 0.0708 |
| model_b_clean_v2 | True | 401 | 38 | 241 | 0.9134 | 0.6246 | 0.7419 | 0.6191 | 0.4722 | 0.8951 |

## Veri seti notları

Model A gerçek yerleşim: `images\resim + labels\labels`.
Model A görüntü=300, etiket=300, GT kutu=443.
Model B görüntü=378, etiket=378, GT kutu=642.
Model A etiketleri değerlendirmede wild_boar=0 olarak eşlendi; veriler değiştirilmedi.
SHA256 görüntü kesişimleri: Model A/Model B=80, Model A/eski prepared=80.
KNN bankasının kaynak görüntü metadata'sı tam hash listesi sunmadığı için KNN bağımsızlığı kesin kanıtlanmamıştır.

## Metrik yöntemi

mAP, IoU 0.50–0.95 arasında 0.05 adımlı 101 noktalı interpolasyonlu AP ortalamasıdır. OOD açıkken yalnızca KNOWN kutular tahmine alınır; confidence sıralaması YOLO confidence değeridir.
