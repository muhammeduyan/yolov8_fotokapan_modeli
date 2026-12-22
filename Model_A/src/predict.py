#!/usr/bin/env python3
"""
predict.py: Model A (Local Wild Boar v0.4) için İlkeli OOD Filtreleme CLI Aracı.

Kullanım:
    python src/predict.py --calibrate
    python src/predict.py --source samples/02_same_goat.jpg
    python src/predict.py --benchmark
"""

import argparse
from pathlib import Path
import pandas as pd

try:
    from src.detector import ModelAKNNFilter, PROJECT_ROOT, VALID_OOD_MODES
except ImportError:
    from detector import ModelAKNNFilter, PROJECT_ROOT, VALID_OOD_MODES

DEFAULT_MIXED_TEST_DIR = Path("/Users/muhammed/Desktop/test")

MODE_TITLES = {
    "clean": "3-HİPOTEZLİ CONFORMAL IUT + BONFERRONI FWER",
    "mahalanobis": "TEK SINIFLI RESNET-50 MAHALANOBIS (KNN YOK)",
    "mahalanobis_yolo": "YOLO-İÇİ 80-B MAHALANOBIS (RESNET-50 YOK, KNN YOK)",
    "energy_yolo": "YOLO-İÇİ ENERGY SCORE (LIU ET AL., NEURIPS 2020)",
    "vim_yolo": "YOLO-İÇİ ViM (WANG ET AL., CVPR 2022)",
    "react_dice_yolo": "YOLO-İÇİ ReAct + DICE (NEURIPS 2021 / ECCV 2022)",
    "vim": "BOAR-TARGETED ViM (WANG ET AL., CVPR 2022)",
    "vim_react": "BOAR-TARGETED ViM + ReAct (CVPR 2022 / NEURIPS 2021)",
    "vim_vanilla": "STANDART IMAGENET-1000 ViM ABLASYONU",
    "iut_vim": "HİBRİT 3-HİPOTEZLİ CONFORMAL IUT-ViM + BONFERRONI FWER",
    "legacy": "ESKİ v0.4 ÇİFT BANKALI KNN (KARŞILAŞTIRMA)",
}


def _resolve_source_path(source_path):
    """Göreli görsel yolunu önce çalışma dizininde, bulunamazsa Model_A kökünde arar."""
    p = Path(str(source_path)).expanduser()
    if not p.is_absolute() and not p.exists():
        candidate = PROJECT_ROOT / p
        if candidate.exists():
            return str(candidate)
    return str(source_path)


def print_calibration_report(detector):
    """Referans bankası istatistiklerini ve otomatik kalibrasyon (tau) özetini yazdırır."""
    stats = detector.get_calibration_summary()
    n_bg_patches = stats.get("n_bg_patches", 0)
    n_val_bg = stats.get("n_val_bg_patches", 0)
    n_raw_tr = stats.get("n_train_boxes_raw", stats["n_train_boxes"])
    mode = stats.get("ood_mode", "clean")
    title = MODE_TITLES.get(mode, mode.upper())
    is_bonf = mode in ("clean", "iut_vim")
    extra_params = []
    if stats.get("subspace_dim"):
        extra_params.append(f"D={stats['subspace_dim']}")
    if "vim_alpha" in stats:
        extra_params.append(f"α_vim={stats['vim_alpha']:.4f}")
    if "react_clip_c" in stats:
        extra_params.append(f"c={stats['react_clip_c']:.4f}")
    if stats.get("k"):
        extra_params.append(f"k={stats['k']}")
    extra_params.append(f"T={stats.get('semantic_temperature', 1.0):.2f}")
    extra_params.append(f"bank={stats.get('bank_size_mb', 0.0):.2f} MB")

    print("\n" + "=" * 78)
    print(f"OTOMATİK EŞİK KALİBRASYONU RAPORU ({title})")
    print("=" * 78)
    print(f"OOD Modu / Referans Banka : {mode} | {Path(stats['model_path']).name} + {Path(stats['bank_path']).name}")
    print(f"Şema / Parametreler       : {stats.get('schema_version', 'unknown')} | {' | '.join(extra_params)}")
    print(f"1. Temiz Domuz Bankası    : {stats['n_train_imgs']} görsel | {stats['n_train_boxes']} temiz kutu (ham: {n_raw_tr})")
    print(f"2. Arka Plan Bankası (BG) : {n_bg_patches} eğitim yaması (IoU=0) | {n_val_bg} ayrık doğrulama BG yaması")
    print(f"3. Kalibrasyon Seti (Val) : {stats['n_val_imgs']} görsel  | {stats['n_val_boxes']} gerçek yaban domuzu kutusu")
    if stats["n_test_boxes"] > 0:
        print(f"4. Doğrulama Seti (Test)  : {stats['n_test_imgs']} görsel  | {stats['n_test_boxes']} gerçek yaban domuzu kutusu")
    else:
        print("4. Test/OOD Sızıntısı     : YOK (yalnızca train/val üzerinden üretilmiştir)")
    print("-" * 78)
    print(f"DOĞRULAMA (VAL) SETİ SKOR DAĞILIMI ({stats['n_val_boxes']} Gerçek Yaban Domuzu):")
    print(f"   • Ortalama (Mean) Skor         : {stats['val_mean']:.4f}")
    print(f"   • Ortanca (Median / %50)       : {stats['val_median']:.4f}")
    print(f"   • 10. Yüzdelik Dilim (%90 TPR) : {stats['val_p10']:.4f}")
    print(f"   •  5. Yüzdelik Dilim (Val p05) : {stats['val_p05']:.4f}" + ("  (referans)" if is_bonf else "  <-- [OTOMATİK EŞİK]"))
    print(f"   •  1. Yüzdelik Dilim (Val p01) : {stats['val_p01']:.4f}")
    print("-" * 78)
    if is_bonf:
        print(f"✅ BONFERRONI EŞİĞİ (tau = α/3)       : {stats['calibrated_tau']:.4f} (α={stats['percentile']/100:.2f})")
    else:
        print(f"✅ OTOMATİK EŞİK (tau = Val p{stats['percentile']:g})     : {stats['calibrated_tau']:.4f}")
    print(
        f"✅ VAL SETİ GERÇEK DOMUZ KORUMA (TPR) : {stats['val_tpr_count']}/{stats['n_val_boxes']} "
        f"(%{stats['val_tpr_pct']:.2f})"
    )
    if stats["n_test_boxes"] > 0:
        print(
            f"✅ TEST SETİ GERÇEK DOMUZ KORUMA (TPR): {stats['test_tpr_count']}/{stats['n_test_boxes']} "
            f"(%{stats['test_tpr_pct']:.2f}) | Test Ortanca Skor: {stats['test_median']:.4f}"
        )
    if "val_bg_reject_pct" in stats and n_val_bg > 0:
        print(f"🌲 AYRIK VAL ARKA PLAN REDDETME ORANI : %{stats['val_bg_reject_pct']:.2f} ({n_val_bg} görülmemiş BG yamasında)")
    elif "bg_reject_pct" in stats:
        print(f"🌲 ARKA PLAN REDDETME ORANI           : %{stats['bg_reject_pct']:.2f} ({n_bg_patches} BG yamasında)")
    print("=" * 78)


def run_single_prediction(detector, source_path, save_dir, conf=0.25):
    """Tek bir görselde ham YOLO ve ilkeli OOD filtreli tespitleri çalıştırıp sonuçları raporlar."""
    resolved_source = _resolve_source_path(source_path)
    stats = detector.get_calibration_summary()
    n_boar_boxes = f"{stats['n_train_boxes']:,}".replace(",", ".")
    n_bg_patches = f"{stats.get('n_bg_patches', 0):,}".replace(",", ".")
    target_tpr = 100.0 - float(getattr(detector, "percentile", 5.0))

    mode = stats.get("ood_mode", "clean")
    is_bonf = mode in ("clean", "iut_vim")
    if detector.is_auto_calibrated:
        mode_label = (
            f"BONFERRONI FWER (α={float(getattr(detector, 'percentile', 5.0))/100:.2f} -> tau=α/3={detector.threshold:.4f})"
            if is_bonf
            else f"OTOMATİK VAL P{float(getattr(detector, 'percentile', 5.0)):g} (tau={detector.threshold:.4f})"
        )
    else:
        mode_label = f"MANUEL ({detector.threshold:.4f})"
    print("=" * 78)
    print(f"GÖRSEL ANALİZİ : {resolved_source}")
    print(f"OOD Modu       : {mode} (bank={stats.get('bank_size_mb', 0.0):.2f} MB)")
    print(f"Eşik Değeri    : {mode_label}")
    if mode in ("vim", "vim_react", "vim_vanilla"):
        print(f"Eğitim Kaynağı : {n_boar_boxes} Temiz Domuz Kutusu (D={stats.get('subspace_dim', '-')}, kompakt alt-uzay; KNN albümü yok)")
    elif mode == "mahalanobis":
        print(f"Eğitim Kaynağı : {n_boar_boxes} Temiz Domuz Kutusu (tek Gaussian mu/prec; KNN albümü yok, BG bankası yok)")
    elif mode in ("mahalanobis_yolo", "energy_yolo", "vim_yolo", "react_dice_yolo"):
        print(f"Eğitim Kaynağı : {n_boar_boxes} Temiz YOLO Kutusu (3 ölçek × 80-B; ResNet-50 yok, KNN yok)")
    else:
        print(f"Referans Banka : {n_boar_boxes} Temiz Domuz Kutusu + {n_bg_patches} Arka Plan Yaması (IoU=0)")
    print("=" * 78)

    res = detector.predict(resolved_source, conf=conf, save_dir=save_dir)

    print("\n1. Standart Model A (Filtresiz):")
    if res["raw_detections"]:
        for i, d in enumerate(res["raw_detections"], 1):
            print(f"   🔸 Kutu {i}: {d['class']} | YOLO Güven Skoru: %{d['conf']*100:.1f} ({d['conf']:.4f})")
    else:
        print("   Tespit yok (Boş).")

    print(f"\n2. OOD Filtreli Model A ({MODE_TITLES.get(mode, mode.upper())}):")
    if res["filtered_detections"]:
        for d in res["filtered_detections"]:
            print(
                f"   ✅ ONAYLANDI (GERÇEK YABAN DOMUZU): {d['class']} | "
                f"YOLO Güven: %{d['conf']*100:.1f} | Birleşik Skor: {d['sim']:.4f} (>= Eşik {detector.threshold:.4f})"
            )
    if res["suppressed_detections"]:
        for d in res["suppressed_detections"]:
            print(
                f"   🚫 ELENDİ (KUTU SİLİNDİ)          : "
                f"YOLO Güven: %{d['conf']*100:.1f} | Birleşik Skor: {d['sim']:.4f} (< Eşik {detector.threshold:.4f})"
            )
    if not res["filtered_detections"] and not res["suppressed_detections"]:
        print("   Tespit yok (Boş).")

    if res["saved_files"]:
        print("\nKaydedilen Görseller:")
        print(f"   Ham Model A Çıktısı   : {res['saved_files']['raw']}")
        print(f"   Filtreli Model Çıktısı: {res['saved_files']['filtered']}")
    print("=" * 78)


def _run_live_challenge_benchmark(detector, df, mixed_dir: Path, conf=0.25):
    """100 negatif challenge görselini güncel YOLO + OOD filtresi üzerinde canlı çalıştırır."""
    mixed_files = {p.name: p for p in mixed_dir.iterdir() if p.is_file()}
    results_by_species = {}
    for species, group in df.groupby("expected_class"):
        total = len(group)
        raw_fp = 0
        filt_fp = 0
        for _, row in group.iterrows():
            orig = Path(str(row["original_path"])).name
            matches = [p for name, p in mixed_files.items() if name.endswith("_" + orig)]
            if len(matches) != 1:
                raise FileNotFoundError(f"Challenge görseli eşleşmedi: {orig} ({len(matches)} eşleşme)")
            res = detector.predict(matches[0], conf=conf, save_dir=None)
            if len(res["raw_detections"]) > 0:
                raw_fp += 1
            if len(res["filtered_detections"]) > 0:
                filt_fp += 1
        results_by_species[species] = (raw_fp, filt_fp, total)
    return results_by_species


def run_benchmark(detector, conf=0.25, challenge_dir=None):
    """Kalibrasyon özetini ve negatif OOD challenge görselleri üzerindeki yanlış pozitif oranlarını raporlar."""
    print_calibration_report(detector)

    manifest_path = PROJECT_ROOT / "model" / "benchmark_manifest.csv"
    if not manifest_path.exists():
        print(f"Hata: Manifest bulunamadı: {manifest_path}")
        return

    df = pd.read_csv(str(manifest_path), encoding="utf-8-sig")
    if df.empty or not {"expected_class", "filename"}.issubset(df.columns):
        print(f"Hata: Geçersiz veya boş benchmark manifesti: {manifest_path}")
        return

    tau = detector.threshold
    d = detector.calibration_data
    img_dir = Path(challenge_dir) if challenge_dir else DEFAULT_MIXED_TEST_DIR

    if img_dir.exists() and "original_path" in df.columns:
        source_label = f"Canlı Çıkarım: {img_dir}"
        results_by_species = _run_live_challenge_benchmark(detector, df, img_dir, conf=conf)
    elif d is not None and "s_ch" in d and "chal_fnames" in d:
        source_label = "Önbellek (s_ch)"
        s_ch = d["s_ch"]
        chal_fnames = d["chal_fnames"]
        results_by_species = {}
        for species, group in df.groupby("expected_class"):
            total = len(group)
            fnames_set = set(group["filename"].tolist())
            raw_fp_files = set()
            filt_fp_files = set()
            for fn, score in zip(chal_fnames, s_ch):
                if fn in fnames_set:
                    raw_fp_files.add(fn)
                    if score >= tau:
                        filt_fp_files.add(fn)
            results_by_species[species] = (len(raw_fp_files), len(filt_fp_files), total)
    else:
        print(f"Hata: Ne challenge görsel klasörü ({img_dir}) ne de önbellek challenge skorları (s_ch) bulundu.")
        return

    print("\n" + "=" * 78)
    print(f"{len(df)} NEGATİF CHALLENGE GÖRSELİ BENCHMARK TESTİ (tau = {tau:.4f} | {source_label})")
    print("=" * 78)

    print(f"\n{'Tür (Species)':<22} | {'Ham Model A (FP)':<22} | {'İlkeli OOD Filtre (FP)':<22}")
    print("-" * 74)

    tot_raw, tot_filt, tot_all = 0, 0, 0
    for sp, (raw, filt, tot) in sorted(results_by_species.items()):
        raw_pct = (raw / tot * 100) if tot > 0 else 0.0
        filt_pct = (filt / tot * 100) if tot > 0 else 0.0
        print(
            f"{sp:<22} | {raw:2d}/{tot} (%{raw_pct:5.1f})          | {filt:2d}/{tot} (%{filt_pct:5.1f})"
        )
        tot_raw += raw
        tot_filt += filt
        tot_all += tot

    print("-" * 74)
    reduction = ((tot_raw - tot_filt) / tot_raw * 100) if tot_raw > 0 else 0.0
    tot_raw_pct = (tot_raw / tot_all * 100) if tot_all > 0 else 0.0
    tot_filt_pct = (tot_filt / tot_all * 100) if tot_all > 0 else 0.0
    print(
        f"{'GENEL TOPLAM':<22} | {tot_raw:2d}/{tot_all} (%{tot_raw_pct:5.1f})         | {tot_filt:2d}/{tot_all} (%{tot_filt_pct:5.1f})"
    )
    print(f"\n🎯 Yanlış Pozitif (False Positive) Azaltma Başarısı : %{reduction:.1f} ({tot_raw} -> {tot_filt})")
    stats = detector.get_calibration_summary()
    if stats["n_test_boxes"] > 0:
        print(
            f"🐗 Gerçek Yaban Domuzu Koruma Oranı (Test ID TPR)  : %{stats['test_tpr_pct']:.2f} "
            f"({stats['test_tpr_count']}/{stats['n_test_boxes']} kutu)"
        )
    else:
        print(
            f"🐗 Doğrulama Domuz Koruma Oranı (Val ID TPR)       : %{stats['val_tpr_pct']:.2f} "
            f"({stats['val_tpr_count']}/{stats['n_val_boxes']} kutu)"
        )
    print("=" * 78)


def main():
    """Komut satırı argümanlarını ayrıştırır ve kalibrasyon, benchmark veya tekil görsel tahmini çalıştırır."""
    parser = argparse.ArgumentParser(
        description="Model A İlkeli, Sıfır Sızıntılı OOD Filtreleme CLI"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="samples/02_same_goat.jpg",
        help="Test edilecek görsel yolu",
    )
    parser.add_argument(
        "--ood-mode",
        type=str,
        default="clean",
        choices=list(VALID_OOD_MODES),
        help="OOD filtre modu (varsayılan: clean)",
    )
    parser.add_argument(
        "--bank",
        type=str,
        default=None,
        help="Referans bankası .npz yolu (boşsa moda uygun varsayılan kullanılır)",
    )
    parser.add_argument(
        "--vim-bank",
        type=str,
        default=None,
        help="ViM referans bankası .npz yolu (varsayılan: model/vim_bank.npz)",
    )
    parser.add_argument(
        "--mahalanobis-bank",
        type=str,
        default=None,
        help="Mahalanobis referans bankası .npz yolu (varsayılan: model/mahalanobis_bank.npz)",
    )
    parser.add_argument(
        "--yolo-logit-bank",
        type=str,
        default=None,
        help="YOLO logit OOD bankası .npz yolu (varsayılan: model/yolo_logit_ood_bank.npz)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Benzerlik eşik değeri (Boş bırakılırsa Val setinden otomatik kalibre edilen tau kullanılır)",
    )
    parser.add_argument(
        "--percentile",
        type=float,
        default=5.0,
        help="Doğrulama (val) seti yüzdelik dilimi (varsayılan: 5.0 -> %%95 TPR garantisi)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="YOLO minimum güven eşiği (varsayılan: 0.25)",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "knn_predictions"),
        help="Sonuç görsellerinin kaydedileceği klasör (varsayılan: Model_A/outputs/knn_predictions)",
    )
    parser.add_argument(
        "--challenge-dir",
        type=str,
        default=None,
        help="100 negatif challenge görsellerinin bulunduğu klasör (varsayılan: /Users/muhammed/Desktop/test)",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Kalibre edilmiş referans bankası üzerinden otomatik eşik kalibrasyonu raporunu göster",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Kalibrasyon özetini ve 100 negatif OOD challenge testini canlı çalıştır",
    )

    args = parser.parse_args()

    if not (0.0 <= args.percentile <= 100.0):
        parser.error("--percentile değeri 0 ile 100 arasında olmalıdır.")
    if not (0.0 <= args.conf <= 1.0):
        parser.error("--conf değeri 0.0 ile 1.0 arasında olmalıdır.")

    detector = ModelAKNNFilter(
        bank_path=args.bank,
        threshold=args.threshold,
        percentile=args.percentile,
        ood_mode=args.ood_mode,
        vim_bank_path=args.vim_bank,
        mahalanobis_bank_path=args.mahalanobis_bank,
        yolo_logit_bank_path=args.yolo_logit_bank,
    )

    if args.calibrate:
        print_calibration_report(detector)
    elif args.benchmark:
        run_benchmark(detector, conf=args.conf, challenge_dir=args.challenge_dir)
    else:
        run_single_prediction(detector, args.source, args.save_dir, conf=args.conf)


if __name__ == "__main__":
    main()
