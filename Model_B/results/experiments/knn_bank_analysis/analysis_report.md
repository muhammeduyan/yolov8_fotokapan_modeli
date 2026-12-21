# Model B BioCLIP + KNN bank analizi

## Kısa cevap

Yaban keçisi için sorun **referans sayısının az olması değil**. Bankta wild_goat için 2062 embedding var ve bu dört sınıf içindeki en büyük sayıdır. Ancak bu embeddingler yalnızca yaklaşık 560 görüntüden geliyor, görüntü başına crop sayısı diğer sınıflardan daha yüksek ve sınıf içi embedding çeşitliliği belirgin biçimde fazla. Bu nedenle asıl şüphe **kaynak/crop dağılımı ile gerçek YOLO crop’larının uyuşmaması**; yalnızca “daha fazla wild_goat embedding ekleyelim” açıklaması desteklenmiyor.

## Bank içeriği

Aktif bank: `models/ood/e5b_v1/reference_bank.npz`

- Boyut: 4786 x 512, float32
- Kaynak split: eski OOD embedding manifestinin `train` bölümü
- Görüntü sayısı: 2240; sınıf başına 560
- K sınıfı: 5
- Aktif fingerprint: `805c35a6f0e07787d02fd71b8eaa3fe20b842066e806739eeb99dcb5e56dcef8`

| Sınıf | Crop | Görüntü | Crop/görüntü | En fazla crop/görüntü | Prototipe cosine medyanı |
|---|---:|---:|---:|---:|---:|
| wild_goat | 2062 | 560 | 3.68 | 18 | 0.6189 |
| equus_quagga | 967 | 560 | 1.73 | 14 | 0.7741 |
| loxodonta_africana | 917 | 560 | 1.64 | 9 | 0.6850 |
| wild_boar | 840 | 560 | 1.50 | 13 | 0.6783 |

Wild_goat sayıca büyük olmasına rağmen prototipe benzerliği en düşük. Bu, sınıfın embedding uzayında daha dağınık olduğunu gösterir. KNN kodu sınıf başına top-k benzerlik ortalaması kullandığı için ham crop sayısındaki fazlalık tek başına problemi çözmez.

## Kaynak ve crop bulguları

Eski manifestte:

- wild_goat: `external_v0.1`, tüm train crop’ları `EXT_` görüntülerinden
- wild_boar: `local_v0.2`, tüm train crop’ları `LOCAL_` görüntülerinden
- equus_quagga ve loxodonta_africana: `external_v0.1`

Embedding metadata’sındaki crop yöntemi, etiket kutusunu normalize edilmiş YOLO/annotation koordinatlarından clipped pixel rectangle’a çevirmek ve doğrudan crop’lamaktır. Crop genişletmesi, padding veya context ring yoktur. Aktif sorgu tarafında da YOLO kutusu floor/ceil ile clipped pixel rectangle’a çevrilip doğrudan crop’lanıyor. Dolayısıyla açık bir koordinat dönüşüm hatası bulunmadı; fakat referans crop’ları kusursuz annotation kutuları, sorgular ise tahmin kutuları olduğu için kutu hatası ve context farkı olasıdır.

## Wild_goat neden zor görünüyor?

Reddedilen doğru wild_goat adaylarında önceki kayıtların medyanları:

- YOLO confidence: 0.5968
- KNN distance: 0.2741
- KNN margin: 0.0643
- SpeciesNet confidence: 0.6237

Bu değerler, yaban keçisi crop’larının KNN’de başka sınıflardan yeterince ayrışmadığını ve tahmin kutularındaki görüntü bağlamının referans kutularından farklı olabildiğini gösterir. Ayrıca referans bankta wild_goat’ın crop/görüntü oranı yüksek olduğu için aynı görüntüdeki çoklu kutular bankta daha fazla ağırlık taşıyor; ancak `ReferenceBank` sınıf başına top-k kullandığından bu durum doğrudan “az örnek” sorunu değildir.

## Veri bağımsızlığı

Kaynak train/val/test ayrımı ve crop metadata’sı mevcut. Buna rağmen bu bankın YOLO eğitimi, learned gate veya OOD kalibrasyon kaynaklarından tamamen bağımsız olduğu doğrulanamadı. Bu nedenle clean_v2 test görüntüleri veya 420 UNKNOWN koleksiyonu bankaya eklenmedi ve yeni banka oluşturulmadı.

## Deneysel seçenekler

Bağımsız geliştirme verisi doğrulanmadan üretim bankası değiştirilmeyecek. Bağımsız veri sağlanırsa küçük ve izole deneyler şu sırayla yapılabilir:

1. **Crop uyumu:** referans ve sorgu için aynı clipped box kuralını koruyup, yalnızca sabit context expansion oranlarını (ör. 0%, 10%, 20%) ayrı bankalarda test etmek.
2. **Wild_goat kaynak dengesi:** aynı sayıda görüntüden, görüntü başına en fazla sabit sayıda crop seçmek; böylece çok kutulu görüntülerin etkisini azaltmak.
3. **Çeşitlilik seçimi:** wild_goat train crop’larından embedding uzayında birbirine çok benzeyen örnekleri azaltıp poz/ölçek/ışık çeşitliliğini korumak.
4. **Source-group holdout:** kamera/sequence/source gruplarını ayırarak banka ve geliştirme skorlarını farklı gruplarda ölçmek.

Her deney için banka fingerprint’i, kaynak görüntü listesi, crop yöntemi ve tekrar üretilebilirlik kaydı tutulmalı; ardından bağımsız testte doğrulanmalıdır.

## Son karar

Bugünkü kanıtla cevap: **Yaban keçisi KNN bankamız sayıca yetersiz değil; temel şüphe kaynak/crop dağılımı ve BioCLIP embeddinglerinin wild_goat sınıfında dağınık olmasıdır.** Crop genişletmenin etkisi henüz bağımsız geliştirme verisinde ölçülmediği için “kesin sorun crop” denemez. Mevcut bank ve `src/ood.py` değiştirilmedi.
