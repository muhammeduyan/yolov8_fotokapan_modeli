"""
Model A (Local Wild Boar v0.4 - Tek Sınıflı Yaban Domuzu) için
İlkeli, Sıfır Sızıntılı (Zero-Leakage) OOD Filtresi.

Desteklenen `ood_mode` modları:
- `"clean"` (varsayılan): 3-Hipotezli Conformal Kesişim-Birleşim Testi (Berger 1982 IUT)
  + Bonferroni FWER (`alpha / 3 = 0.0167`), `clean_bank.npz`.
- `"mahalanobis"`: Tek başına ResNet-50 Ledoit-Wolf Mahalanobis (KNN yok, BG bankası yok,
  sabit tür listesi yok, sihirli ağırlık yok), `mahalanobis_bank.npz`.
- `"mahalanobis_yolo"`: %100 YOLO-içi ölçek bazlı 80-B Ledoit-Wolf Mahalanobis
  (ResNet-50 yok, KNN yok), `mahalanobis_bank.npz`.
- `"vim"`, `"vim_react"`, `"vim_vanilla"`, `"iut_vim"`: ViM modları (`vim_bank.npz`).
- `"legacy"`: Karşılaştırma amacıyla eski v0.4 KNN filtresi (`knn_bank.npz`).
"""

from pathlib import Path
import sys
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from ultralytics import YOLO

try:
    from src.mahalanobis_ood import (
        ResNetMahalanobisScorer,
        YoloDetectFeatureHook,
        YoloMahalanobisScorer,
    )
    from src.ood_scoring import PrincipledOODScorer, l2_normalize
    from src.vim_ood import BoarViMScorer, IUTViMScorer
    from src.yolo_logit_ood import (
        YOLO_INTERNAL_MODES,
        YoloEnergyScorer,
        YoloReactDiceScorer,
        YoloViMScorer,
    )
except ImportError:
    from mahalanobis_ood import (
        ResNetMahalanobisScorer,
        YoloDetectFeatureHook,
        YoloMahalanobisScorer,
    )
    from ood_scoring import PrincipledOODScorer, l2_normalize
    from vim_ood import BoarViMScorer, IUTViMScorer
    from yolo_logit_ood import (
        YOLO_INTERNAL_MODES,
        YoloEnergyScorer,
        YoloReactDiceScorer,
        YoloViMScorer,
    )

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VALID_OOD_MODES = (
    "clean",
    "mahalanobis",
    "mahalanobis_yolo",
    "energy_yolo",
    "vim_yolo",
    "react_dice_yolo",
    "vim",
    "vim_react",
    "iut_vim",
    "vim_vanilla",
    "legacy",
)


class ModelAKNNFilter:
    """YOLOv8n tespitlerini seçili OOD filtresi ile doğrulayan sınıf."""

    def __init__(
        self,
        model_path=None,
        bank_path=None,
        threshold=None,
        percentile=5.0,
        device=None,
        ood_mode="clean",
        vim_bank_path=None,
        mahalanobis_bank_path=None,
        yolo_logit_bank_path=None,
    ):
        """Model ağırlıklarını, gerekli öznitelik çıkarıcıyı ve referans bankasını yükler."""
        self.percentile = float(percentile)
        if not (0.0 <= self.percentile <= 100.0):
            raise ValueError(f"percentile 0 ile 100 arasında olmalıdır: {percentile}")

        self.ood_mode = str(ood_mode).strip().lower()
        if self.ood_mode not in VALID_OOD_MODES:
            raise ValueError(f"Geçersiz ood_mode '{ood_mode}'. Desteklenenler: {VALID_OOD_MODES}")

        if device:
            dev_str = str(device).strip()
            self.device = f"cuda:{dev_str}" if dev_str.isdigit() else dev_str
        elif torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

        self.model_path = (
            self._resolve_input_path(model_path) if model_path else PROJECT_ROOT / "model" / "best.pt"
        )
        if not self.model_path.exists():
            raise FileNotFoundError(f"YOLO model dosyası bulunamadı: {self.model_path}")

        if bank_path:
            resolved_bank = self._resolve_input_path(bank_path)
        elif self.ood_mode in ("vim", "vim_react", "vim_vanilla"):
            resolved_bank = PROJECT_ROOT / "model" / "vim_bank.npz"
        elif self.ood_mode in ("mahalanobis", "mahalanobis_yolo"):
            resolved_bank = PROJECT_ROOT / "model" / "mahalanobis_bank.npz"
        elif self.ood_mode in ("energy_yolo", "vim_yolo", "react_dice_yolo"):
            resolved_bank = PROJECT_ROOT / "model" / "yolo_logit_ood_bank.npz"
        elif self.ood_mode == "legacy":
            resolved_bank = PROJECT_ROOT / "model" / "knn_bank.npz"
        else:
            resolved_bank = PROJECT_ROOT / "model" / "clean_bank.npz"
        self.bank_path = resolved_bank

        if vim_bank_path:
            self.vim_bank_path = self._resolve_input_path(vim_bank_path)
        elif self.ood_mode in ("vim", "vim_react", "vim_vanilla") and bank_path:
            self.vim_bank_path = resolved_bank
        else:
            self.vim_bank_path = PROJECT_ROOT / "model" / "vim_bank.npz"

        if mahalanobis_bank_path:
            self.mahalanobis_bank_path = self._resolve_input_path(mahalanobis_bank_path)
        elif self.ood_mode in ("mahalanobis", "mahalanobis_yolo") and bank_path:
            self.mahalanobis_bank_path = resolved_bank
        else:
            self.mahalanobis_bank_path = PROJECT_ROOT / "model" / "mahalanobis_bank.npz"

        if yolo_logit_bank_path:
            self.yolo_logit_bank_path = self._resolve_input_path(yolo_logit_bank_path)
        elif self.ood_mode in ("energy_yolo", "vim_yolo", "react_dice_yolo") and bank_path:
            self.yolo_logit_bank_path = resolved_bank
        else:
            self.yolo_logit_bank_path = PROJECT_ROOT / "model" / "yolo_logit_ood_bank.npz"

        # 1. Local Wild Boar v0.4 (YOLOv8n)
        self.yolo = YOLO(str(self.model_path))

        # 2. Dondurulmuş ResNet-50 omurgası (YOLO-içi modlarda hiç yüklenmez!)
        if self.ood_mode in YOLO_INTERNAL_MODES:
            self.resnet_backbone = None
            self.W_fc = None
            self.b_fc = None
            self.im_mean = None
            self.im_std = None
        else:
            resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            self.resnet_backbone = nn.Sequential(*list(resnet.children())[:-1]).to(self.device)
            self.resnet_backbone.eval()
            self.W_fc = resnet.fc.weight.detach().cpu().numpy().astype(np.float32)
            self.b_fc = resnet.fc.bias.detach().cpu().numpy().astype(np.float32)
            self.im_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
            self.im_std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

        # 3. Referans bankası ve puanlayıcı yükleniyor
        self.calibration_data = None
        self.vim_calibration_data = None
        self.scorer = None
        self._legacy_scorer = None
        self.U_tr = None
        self.U_bg = None
        self.k = 10
        self.auto_threshold = 0.0

        self._load_calibrated_bank()

        if threshold is None:
            self.threshold = self.auto_threshold
            self.is_auto_calibrated = True
        else:
            self.threshold = float(threshold)
            self.is_auto_calibrated = False

    @staticmethod
    def _resolve_input_path(path):
        p = Path(str(path)).expanduser()
        if not p.is_absolute() and not p.exists():
            candidate = PROJECT_ROOT / p
            if candidate.exists():
                return candidate
        return p

    @staticmethod
    def _resolve_save_dir(save_dir):
        out_dir = Path(str(save_dir)).expanduser()
        if out_dir.is_absolute() or out_dir.exists():
            return out_dir
        if (PROJECT_ROOT / out_dir).exists() or (
            len(out_dir.parts) > 1
            and (PROJECT_ROOT / out_dir.parts[0]).exists()
            and not Path(out_dir.parts[0]).exists()
        ):
            return PROJECT_ROOT / out_dir
        return out_dir

    @staticmethod
    def _l2_normalize(x):
        return l2_normalize(x).astype(np.float32)

    def _extract_crops_raw_resnet(self, crops_bgr):
        if self.resnet_backbone is None:
            raise RuntimeError("ResNet-50 omurgası mahalanobis_yolo modunda yüklenmez.")
        if not crops_bgr:
            return np.empty((0, 2048), dtype=np.float32)
        chw_list = []
        for crop in crops_bgr:
            if crop is None or crop.size == 0:
                raise ValueError("Kırpılan görsel bölgesi boş olamaz.")
            resized = cv2.resize(crop, (224, 224))
            chw_list.append(resized[:, :, ::-1].transpose(2, 0, 1).copy())
        batch = np.stack(chw_list, axis=0)
        t_batch = torch.from_numpy(batch).float().to(self.device) / 255.0
        t_batch = (t_batch - self.im_mean) / self.im_std
        with torch.no_grad():
            feats = self.resnet_backbone(t_batch).flatten(1).cpu().numpy()
        return feats.astype(np.float32)

    def _extract_crop_raw_resnet(self, crop_bgr):
        return self._extract_crops_raw_resnet([crop_bgr])[0]

    def compute_calibrated_similarity(self, raw_vec, scale_indices=None):
        """Öznitelik vektörünü aktif OOD puanlayıcı ile değerlendirir."""
        if self.ood_mode == "legacy":
            arr = np.asarray(raw_vec, dtype=np.float32)
            if arr.ndim == 1:
                return float(self._legacy_scorer.score_batch(arr[np.newaxis, :])[0])
            if arr.ndim == 2:
                return self._legacy_scorer.score_batch(arr)
            raise ValueError(f"raw_vec 1B veya 2B olmalıdır, alınan boyut: {arr.ndim}")
        if self.ood_mode in YOLO_INTERNAL_MODES:
            arr = np.asarray(raw_vec, dtype=np.float32)
            if scale_indices is None:
                raise ValueError(f"{self.ood_mode} modu için scale_indices zorunludur.")
            if arr.ndim == 1:
                return self.scorer.score(arr, int(np.asarray(scale_indices).reshape(-1)[0]))
            return self.scorer.score_batch(arr, scale_indices)
        if self.scorer is None:
            raise RuntimeError("Referans bankası yüklenmedi.")
        return self.scorer.score(raw_vec)

    def _load_calibrated_bank(self):
        if self.ood_mode == "clean":
            if not self.bank_path.exists():
                raise FileNotFoundError(f"Kalibre edilmiş referans bankası bulunamadı: {self.bank_path}")
            with np.load(str(self.bank_path), allow_pickle=True) as data:
                self.calibration_data = {k: data[k] for k in data.files}
            self.scorer = PrincipledOODScorer.from_bank_dict(
                self.calibration_data,
                W_fc=self.W_fc,
                b_fc=self.b_fc,
                percentile=self.percentile,
            )
            self.U_tr = self.scorer.U_tr
            self.U_bg = self.scorer.U_bg
            self.k = self.scorer.k
            self.auto_threshold = self.scorer.auto_threshold
        elif self.ood_mode == "mahalanobis":
            if not self.mahalanobis_bank_path.exists():
                raise FileNotFoundError(f"Mahalanobis bankası bulunamadı: {self.mahalanobis_bank_path}")
            with np.load(str(self.mahalanobis_bank_path), allow_pickle=True) as data:
                self.calibration_data = {k: data[k] for k in data.files}
            self.scorer = ResNetMahalanobisScorer.from_bank_dict(
                self.calibration_data,
                percentile=self.percentile,
            )
            self.k = 0
            self.auto_threshold = self.scorer.auto_threshold
        elif self.ood_mode == "mahalanobis_yolo":
            if not self.mahalanobis_bank_path.exists():
                raise FileNotFoundError(f"Mahalanobis bankası bulunamadı: {self.mahalanobis_bank_path}")
            with np.load(str(self.mahalanobis_bank_path), allow_pickle=True) as data:
                self.calibration_data = {k: data[k] for k in data.files}
            self.scorer = YoloMahalanobisScorer.from_bank_dict(
                self.calibration_data,
                percentile=self.percentile,
            )
            self.k = 0
            self.auto_threshold = self.scorer.auto_threshold
        elif self.ood_mode in ("energy_yolo", "vim_yolo", "react_dice_yolo"):
            if not self.yolo_logit_bank_path.exists():
                raise FileNotFoundError(f"YOLO logit OOD bankası bulunamadı: {self.yolo_logit_bank_path}")
            with np.load(str(self.yolo_logit_bank_path), allow_pickle=True) as data:
                self.calibration_data = {k: data[k] for k in data.files}
            if self.ood_mode == "energy_yolo":
                self.scorer = YoloEnergyScorer.from_bank_dict(self.calibration_data, percentile=self.percentile)
            elif self.ood_mode == "vim_yolo":
                self.scorer = YoloViMScorer.from_bank_dict(self.calibration_data, percentile=self.percentile)
            else:
                self.scorer = YoloReactDiceScorer.from_bank_dict(self.calibration_data, percentile=self.percentile)
            self.k = 0
            self.auto_threshold = self.scorer.auto_threshold
        elif self.ood_mode in ("vim", "vim_react", "vim_vanilla"):
            if not self.vim_bank_path.exists():
                raise FileNotFoundError(f"ViM referans bankası bulunamadı: {self.vim_bank_path}")
            with np.load(str(self.vim_bank_path), allow_pickle=True) as data:
                self.calibration_data = {k: data[k] for k in data.files}
            self.vim_calibration_data = self.calibration_data
            self.scorer = BoarViMScorer.from_bank_dict(
                self.calibration_data,
                W_fc=self.W_fc,
                b_fc=self.b_fc,
                variant=self.ood_mode,
                percentile=self.percentile,
            )
            self.k = 0
            self.auto_threshold = self.scorer.auto_threshold
        elif self.ood_mode == "iut_vim":
            if not self.bank_path.exists():
                raise FileNotFoundError(f"Temiz referans bankası bulunamadı: {self.bank_path}")
            if not self.vim_bank_path.exists():
                raise FileNotFoundError(f"ViM referans bankası bulunamadı: {self.vim_bank_path}")
            with np.load(str(self.bank_path), allow_pickle=True) as data:
                self.calibration_data = {k: data[k] for k in data.files}
            with np.load(str(self.vim_bank_path), allow_pickle=True) as data:
                self.vim_calibration_data = {k: data[k] for k in data.files}
            self.scorer = IUTViMScorer.from_bank_dicts(
                clean_bank=self.calibration_data,
                vim_bank=self.vim_calibration_data,
                W_fc=self.W_fc,
                b_fc=self.b_fc,
                percentile=self.percentile,
            )
            self.U_tr = self.scorer.clean_scorer.U_tr
            self.U_bg = self.scorer.clean_scorer.U_bg
            self.k = self.scorer.clean_scorer.k
            self.auto_threshold = self.scorer.auto_threshold
        elif self.ood_mode == "legacy":
            if not self.bank_path.exists():
                raise FileNotFoundError(f"Eski referans bankası bulunamadı: {self.bank_path}")
            with np.load(str(self.bank_path), allow_pickle=True) as data:
                self.calibration_data = {k: data[k] for k in data.files}
            scripts_dir = str(PROJECT_ROOT / "scripts")
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            from evaluate_comparison import LegacyScorer

            self._legacy_scorer = LegacyScorer(self.bank_path, self.W_fc, self.b_fc, use_context=True)
            self.U_tr = self._legacy_scorer.U_tr
            self.U_bg = self._legacy_scorer.U_bg
            self.k = self._legacy_scorer.k
            s_va = np.asarray(self.calibration_data["s_va"], dtype=np.float64)
            if np.isclose(self.percentile, 5.0) and "tau_95" in self.calibration_data:
                self.auto_threshold = float(self.calibration_data["tau_95"])
            else:
                self.auto_threshold = float(np.percentile(s_va, self.percentile))

    def _bank_size_mb(self) -> float:
        if self.ood_mode == "iut_vim":
            paths = [self.bank_path, self.vim_bank_path]
        elif self.ood_mode in ("vim", "vim_react", "vim_vanilla"):
            paths = [self.vim_bank_path]
        elif self.ood_mode in ("mahalanobis", "mahalanobis_yolo"):
            paths = [self.mahalanobis_bank_path]
        elif self.ood_mode in ("energy_yolo", "vim_yolo", "react_dice_yolo"):
            paths = [self.yolo_logit_bank_path]
        else:
            paths = [self.bank_path]
        return float(sum(p.stat().st_size for p in paths if p.exists()) / (1024.0 * 1024.0))

    def get_calibration_summary(self):
        d = self.calibration_data
        vd = self.vim_calibration_data or {}

        if self.ood_mode == "vim_react":
            s_tr = np.asarray(d.get("s_tr_react", []), dtype=np.float64)
            s_va = np.asarray(d["s_va_react"], dtype=np.float64)
            s_bg = np.asarray(d.get("s_bg_react", []), dtype=np.float64)
            s_bg_va = np.asarray(d.get("s_bg_va_react", []), dtype=np.float64)
        elif self.ood_mode == "vim_vanilla":
            s_tr = np.asarray(d.get("s_tr_vanilla", []), dtype=np.float64)
            s_va = np.asarray(d["s_va_vanilla"], dtype=np.float64)
            s_bg = np.asarray(d.get("s_bg_vanilla", []), dtype=np.float64)
            s_bg_va = np.asarray(d.get("s_bg_va_vanilla", []), dtype=np.float64)
        elif self.ood_mode == "mahalanobis_yolo":
            s_tr = np.asarray(d.get("s_tr_yolo", []), dtype=np.float64)
            s_va = np.asarray(d["s_va_yolo"], dtype=np.float64)
            s_bg = np.asarray([], dtype=np.float64)
            s_bg_va = np.asarray(d.get("s_fp_va_yolo", []), dtype=np.float64)
        elif self.ood_mode == "energy_yolo":
            s_tr = np.asarray(d.get("s_tr_energy", []), dtype=np.float64)
            s_va = np.asarray(d["s_va_energy"], dtype=np.float64)
            s_bg = np.asarray([], dtype=np.float64)
            s_bg_va = np.asarray(d.get("s_fp_va_energy", []), dtype=np.float64)
        elif self.ood_mode == "vim_yolo":
            s_tr = np.asarray(d.get("s_tr_vim", []), dtype=np.float64)
            s_va = np.asarray(d["s_va_vim"], dtype=np.float64)
            s_bg = np.asarray([], dtype=np.float64)
            s_bg_va = np.asarray(d.get("s_fp_va_vim", []), dtype=np.float64)
        elif self.ood_mode == "react_dice_yolo":
            s_tr = np.asarray(d.get("s_tr_rd", []), dtype=np.float64)
            s_va = np.asarray(d["s_va_rd"], dtype=np.float64)
            s_bg = np.asarray([], dtype=np.float64)
            s_bg_va = np.asarray(d.get("s_fp_va_rd", []), dtype=np.float64)
        elif self.ood_mode == "iut_vim":
            s_tr = np.asarray(vd.get("s_tr_iut_vim", []), dtype=np.float64)
            s_va = np.asarray(vd["s_va_iut_vim"], dtype=np.float64)
            s_bg = np.asarray(vd.get("s_bg_iut_vim", []), dtype=np.float64)
            s_bg_va = np.asarray(vd.get("s_bg_va_iut_vim", []), dtype=np.float64)
        else:
            s_tr = np.asarray(d.get("s_tr", []), dtype=np.float64)
            s_va = np.asarray(d["s_va"], dtype=np.float64)
            s_bg = np.asarray(d.get("s_bg", []), dtype=np.float64)
            s_bg_va = np.asarray(d.get("s_bg_va", []), dtype=np.float64)

        s_te = np.asarray(d.get("s_te", []), dtype=np.float64)
        tau = self.auto_threshold
        n_bg = int(len(self.U_bg)) if self.U_bg is not None else int(d.get("n_bg_patches", len(s_bg)))
        n_train_boxes = int(
            d.get(
                "n_yolo_train_boxes" if self.ood_mode == "mahalanobis_yolo" else "n_train_boxes",
                len(self.U_tr) if self.U_tr is not None else len(s_tr),
            )
        )
        if self.ood_mode in ("vim", "vim_react", "vim_vanilla"):
            active_bank_path = self.vim_bank_path
        elif self.ood_mode in ("mahalanobis", "mahalanobis_yolo"):
            active_bank_path = self.mahalanobis_bank_path
        elif self.ood_mode in ("energy_yolo", "vim_yolo", "react_dice_yolo"):
            active_bank_path = self.yolo_logit_bank_path
        else:
            active_bank_path = self.bank_path

        summary = {
            "ood_mode": self.ood_mode,
            "model_path": str(self.model_path),
            "bank_path": str(active_bank_path),
            "bank_size_mb": self._bank_size_mb(),
            "schema_version": self.scorer.schema_version if self.scorer else "legacy_v04",
            "k": int(self.k),
            "semantic_temperature": float(
                getattr(self.scorer, "temperature", getattr(self.scorer, "semantic_temperature", 1.0))
            ) if self.scorer else 1.0,
            "lam_boar": float(d["lam_boar"]) if "lam_boar" in d else 0.0,
            "lam_bg": float(d["lam_bg"]) if "lam_bg" in d else 0.0,
            "n_train_imgs": int(d.get("n_train_imgs", 0)),
            "n_train_boxes_raw": int(d.get("n_train_boxes_raw", n_train_boxes)),
            "n_train_boxes": n_train_boxes,
            "n_bg_patches": n_bg,
            "n_val_imgs": int(d.get("n_val_imgs", 0)),
            "n_val_boxes": int(d.get("n_yolo_val_boxes" if self.ood_mode == "mahalanobis_yolo" else "n_val_boxes", len(s_va))),
            "n_val_bg_patches": int(d.get("n_val_bg_patches", len(s_bg_va))),
            "n_test_imgs": int(d.get("n_test_imgs", 0)),
            "n_test_boxes": int(d.get("n_test_boxes", 0)),
            "percentile": self.percentile,
            "target_val_tpr": 100.0 - self.percentile,
            "calibrated_tau": tau,
            "tau_val_p05": float(np.percentile(s_va, 5.0)),
            "train_mean": float(np.mean(s_tr)) if len(s_tr) > 0 else 0.0,
            "train_median": float(np.median(s_tr)) if len(s_tr) > 0 else 0.0,
            "val_mean": float(np.mean(s_va)),
            "val_median": float(np.median(s_va)),
            "val_p01": float(np.percentile(s_va, 1)),
            "val_p05": float(np.percentile(s_va, 5)),
            "val_p10": float(np.percentile(s_va, 10)),
            "val_tpr_count": int(np.sum(s_va >= tau)),
            "val_tpr_pct": float(np.mean(s_va >= tau) * 100.0),
            "test_mean": float(np.mean(s_te)) if len(s_te) > 0 else 0.0,
            "test_median": float(np.median(s_te)) if len(s_te) > 0 else 0.0,
            "test_tpr_count": int(np.sum(s_te >= tau)) if len(s_te) > 0 else 0,
            "test_tpr_pct": float(np.mean(s_te >= tau) * 100.0) if len(s_te) > 0 else 0.0,
            "bg_reject_pct": float(np.mean(s_bg < tau) * 100.0) if len(s_bg) > 0 else 0.0,
            "val_bg_reject_pct": float(np.mean(s_bg_va < tau) * 100.0) if len(s_bg_va) > 0 else 0.0,
        }
        if self.ood_mode in ("vim", "vim_react", "vim_vanilla", "iut_vim") and self.scorer is not None:
            summary["subspace_dim"] = int(getattr(self.scorer, "subspace_dim", 0))
            summary["vim_alpha"] = float(getattr(self.scorer, "alpha", 0.0))
        if self.ood_mode == "vim_react" and self.scorer is not None:
            summary["react_clip_c"] = float(getattr(self.scorer, "react_clip_c", 0.0))
        if self.ood_mode in YOLO_INTERNAL_MODES and self.scorer is not None:
            summary["feature_dim"] = int(self.scorer.feature_dim)
            summary["yolo_nl"] = int(self.scorer.nl)
        if self.ood_mode == "vim_yolo" and self.scorer is not None:
            summary["subspace_dim"] = int(self.scorer.subspace_dim)
        if self.ood_mode == "react_dice_yolo" and self.scorer is not None:
            summary["p_react"] = float(self.scorer.p_react)
            summary["p_dice"] = float(self.scorer.p_dice)
        return summary

    def predict(self, source_path, conf=0.25, save_dir=None):
        img_path = self._resolve_input_path(source_path)
        if not img_path.exists():
            raise FileNotFoundError(f"Görsel bulunamadı: {source_path} (Denenen yol: {img_path})")
        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"Görsel dosyası okunamadı veya bozuk: {img_path}")

        h, w = img.shape[:2]
        raw_output = img.copy()
        filtered_output = img.copy()

        raw_detections = []
        filtered_detections = []
        suppressed_detections = []

        if self.ood_mode in YOLO_INTERNAL_MODES:
            with YoloDetectFeatureHook(self.yolo, strides=self.scorer.strides, device=self.device) as hook:
                results = self.yolo(img, conf=conf, device=self.device, verbose=False)
                boxes = results[0].boxes
                if boxes is not None and len(boxes) > 0:
                    xyxy_f = boxes.xyxy.cpu().numpy().astype(np.float32)
                    xyxy_list = boxes.xyxy.cpu().numpy().astype(int)
                    conf_list = boxes.conf.cpu().numpy().astype(np.float32)
                    feats, scale_idx, _ = hook.extract_box_features(xyxy_f, conf_list, (h, w))
                    scores = self.scorer.score_batch(feats, scale_idx)

                    for box, c_val, sim_score_val in zip(xyxy_list, conf_list, scores):
                        c = float(c_val)
                        sim_score = float(sim_score_val)
                        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                        cx1, cy1 = max(0, min(w, x1)), max(0, min(h, y1))
                        cx2, cy2 = max(0, min(w, x2)), max(0, min(h, y2))

                        raw_detections.append({"box": box, "conf": c, "class": "wild_boar"})
                        cv2.rectangle(raw_output, (cx1, cy1), (cx2, cy2), (0, 0, 255), 3)
                        cv2.putText(
                            raw_output,
                            f"wild_boar: {c:.2f}",
                            (cx1, max(cy1 - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2,
                        )
                        if sim_score >= self.threshold:
                            filtered_detections.append(
                                {"box": box, "conf": c, "sim": sim_score, "class": "wild_boar"}
                            )
                            cv2.rectangle(filtered_output, (cx1, cy1), (cx2, cy2), (0, 255, 0), 3)
                            cv2.putText(
                                filtered_output,
                                f"wild_boar: {c:.2f} (Score: {sim_score:.4f} >= {self.threshold:.4f})",
                                (cx1, max(cy1 - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.65,
                                (0, 255, 0),
                                2,
                            )
                        else:
                            suppressed_detections.append(
                                {"box": box, "conf": c, "sim": sim_score, "class": "OOD_suppressed"}
                            )
        else:
            results = self.yolo(img, conf=conf, device=self.device, verbose=False)
            boxes = results[0].boxes

            if boxes is not None and len(boxes) > 0:
                xyxy_list = boxes.xyxy.cpu().numpy().astype(int)
                conf_list = boxes.conf.cpu().numpy()

                valid_items = []
                crops = []

                for box, c in zip(xyxy_list, conf_list):
                    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                    cx1, cy1 = max(0, min(w, x1)), max(0, min(h, y1))
                    cx2, cy2 = max(0, min(w, x2)), max(0, min(h, y2))

                    raw_detections.append({"box": box, "conf": float(c), "class": "wild_boar"})

                    cv2.rectangle(raw_output, (cx1, cy1), (cx2, cy2), (0, 0, 255), 3)
                    cv2.putText(
                        raw_output,
                        f"wild_boar: {c:.2f}",
                        (cx1, max(cy1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                    )

                    crop = img[cy1:cy2, cx1:cx2]
                    if crop.size == 0:
                        suppressed_detections.append(
                            {"box": box, "conf": float(c), "sim": 0.0, "class": "OOD_suppressed"}
                        )
                        continue

                    crops.append(crop)
                    valid_items.append((box, (cx1, cy1, cx2, cy2), float(c)))

                if crops:
                    raw_vecs = self._extract_crops_raw_resnet(crops)
                    if self.ood_mode == "legacy":
                        rec = {
                            "boxes": np.asarray([it[0] for it in valid_items], dtype=np.float32),
                            "clamped": np.asarray([it[1] for it in valid_items], dtype=np.int32),
                            "conf": np.asarray([it[2] for it in valid_items], dtype=np.float32),
                            "vecs": raw_vecs,
                            "valid_crop": np.ones(len(valid_items), dtype=bool),
                        }
                        _, scores = self._legacy_scorer.apply_to_record(rec, conf_op=conf)
                    else:
                        scores = np.atleast_1d(self.compute_calibrated_similarity(raw_vecs))

                    for (box, (cx1, cy1, cx2, cy2), c), sim_score_val in zip(valid_items, scores):
                        sim_score = float(sim_score_val)
                        if sim_score >= self.threshold:
                            filtered_detections.append(
                                {"box": box, "conf": c, "sim": sim_score, "class": "wild_boar"}
                            )
                            cv2.rectangle(filtered_output, (cx1, cy1), (cx2, cy2), (0, 255, 0), 3)
                            cv2.putText(
                                filtered_output,
                                f"wild_boar: {c:.2f} (Score: {sim_score:.4f} >= {self.threshold:.4f})",
                                (cx1, max(cy1 - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.65,
                                (0, 255, 0),
                                2,
                            )
                        else:
                            suppressed_detections.append(
                                {"box": box, "conf": c, "sim": sim_score, "class": "OOD_suppressed"}
                            )

        saved_files = {}
        if save_dir:
            out_dir = self._resolve_save_dir(save_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

            raw_file = out_dir / f"raw_model_a_{img_path.name}"
            filtered_file = out_dir / f"knn_filtered_{img_path.name}"

            if not cv2.imwrite(str(raw_file), raw_output):
                raise OSError(f"Ham çıktı görseli kaydedilemedi: {raw_file}")
            if not cv2.imwrite(str(filtered_file), filtered_output):
                raise OSError(f"Filtreli çıktı görseli kaydedilemedi: {filtered_file}")

            saved_files["raw"] = str(raw_file)
            saved_files["filtered"] = str(filtered_file)

        return {
            "source": str(img_path),
            "ood_mode": self.ood_mode,
            "threshold": self.threshold,
            "is_auto_calibrated": self.is_auto_calibrated,
            "raw_detections": raw_detections,
            "filtered_detections": filtered_detections,
            "suppressed_detections": suppressed_detections,
            "saved_files": saved_files,
        }
