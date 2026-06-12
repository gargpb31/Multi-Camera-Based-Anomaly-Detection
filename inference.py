# =============================================================================
# Multi-Camera Anomaly Detection System — Inference Module
# Authors  : Anshu Kumar [IIT2023107], Sunny Garg [IIT2023108],
#            Divyansh Aggarwal [IIT2023111]
# Institute: Indian Institute of Technology
# =============================================================================
import sys
import os
import torch
import cv2
import numpy as np
from collections import deque
from typing import Optional
from PIL import Image
from torchvision import transforms

# ──────────────────────────────────────────────────────────────────────────────
# Model auto-download
# ──────────────────────────────────────────────────────────────────────────────

# Google Drive file ID for the pre-trained HSTforU checkpoint
_GDRIVE_FILE_ID = "1LAwKuEwsxtlJuyO5QRO8aDHfv0i23OEt"

def _ensure_model(model_path: str) -> None:
    """Download ckpt.pth from Google Drive if it is not present locally."""
    if os.path.exists(model_path):
        return
    print(f"[INFO] Model not found at '{model_path}'. Attempting auto-download from Google Drive...")
    try:
        import gdown
        gdown.download(id=_GDRIVE_FILE_ID, output=model_path, quiet=False)
        print(f"[INFO] Download complete: {model_path}")
    except ImportError:
        print(
            "[ERROR] 'gdown' is not installed. "
            "Install it with:  pip install gdown\n"
            "Then download the model manually:\n"
            f"  gdown --id {_GDRIVE_FILE_ID} -O {model_path}\n"
            "Or download from Google Drive:\n"
            "  https://drive.google.com/file/d/1LAwKuEwsxtlJuyO5QRO8aDHfv0i23OEt/view?usp=sharing"
        )
    except Exception as exc:
        print(
            f"[ERROR] Auto-download failed: {exc}\n"
            "Please download 'ckpt.pth' manually from:\n"
            "  https://drive.google.com/file/d/1LAwKuEwsxtlJuyO5QRO8aDHfv0i23OEt/view?usp=sharing"
        )

# Ensure HSTforU is in the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'HSTforU'))
import HSTforU.models as models
from HSTforU.utils.anomaly_score import psnr_park
from tracking import MulticamTracker

# Mocking internal interpolation code
try:
    from torchvision.transforms import InterpolationMode
    def _pil_interp(method):
        return InterpolationMode.BILINEAR
except ImportError:
    pass


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

class DummyConfig:
    class MODEL:
        NAME = 'HSTforU'
        PRETRAINED = ''
    class DATA:
        DATASET = 'ped2'
        NUM_INPUT_FRAMES = 5
        IMG_SIZE = (256, 256)
    GPUS = 'cpu'


def get_transform():
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])


def get_model(model_path, config, device):
    class DummyLogger:
        def info(self, msg): pass
        def warning(self, msg): pass

    # Auto-download if checkpoint is missing
    _ensure_model(model_path)

    model = models.build_model(config, logger=DummyLogger(), is_trained=False)

    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location='cpu')
        model.load_state_dict(checkpoint['model'], strict=False)
        print(f"Loaded weights from {model_path}")
    else:
        print(f"Warning: model path {model_path} not found. Running with untrained weights.")

    model = model.to(device)
    model.eval()
    return model


# ──────────────────────────────────────────────────────────────────────────────
# Adaptive anomaly scorer
# ──────────────────────────────────────────────────────────────────────────────

class AdaptiveAnomalyScorer:
    """
    Maintains a rolling window of PSNR scores and flags values that are
    statistically low (z-score < -1.5).  Falls back to a fixed absolute
    threshold (FALLBACK_THRESHOLD) until enough history is collected.

    Lower PSNR  =  worse reconstruction  =  more anomalous.
    """
    WINDOW_SIZE       = 50    # rolling history length
    Z_THRESHOLD       = -1.5  # flag if z < this (i.e. 1.5 std below mean)
    FALLBACK_THRESHOLD = 18.0  # used before enough history

    def __init__(self):
        self._history: deque[float] = deque(maxlen=self.WINDOW_SIZE)

    def update(self, score: float):
        """Record a new PSNR score."""
        if score is not None and np.isfinite(score):
            self._history.append(score)

    def is_anomaly(self, score: float) -> bool:
        """Return True if *score* is anomalously low relative to history."""
        if score is None or not np.isfinite(score):
            return False

        if len(self._history) < 10:
            # Not enough history yet – use absolute fallback
            return score < self.FALLBACK_THRESHOLD

        arr  = np.array(self._history)
        mean = arr.mean()
        std  = arr.std()

        if std < 1e-4:          # constant signal – can't discriminate
            return score < self.FALLBACK_THRESHOLD

        z = (score - mean) / std
        return z < self.Z_THRESHOLD


# ──────────────────────────────────────────────────────────────────────────────
# Patch PSNR helper
# ──────────────────────────────────────────────────────────────────────────────

def _compute_patch_psnr(
    output_tensor: torch.Tensor,   # (3, 256, 256) in [-1, 1]
    target_tensor: torch.Tensor,   # (3, 256, 256) in [-1, 1]
    box,                            # (x1, y1, x2, y2) in original frame pixels
    frame_w: int,
    frame_h: int,
    model_size: tuple = (256, 256)
) -> Optional[float]:
    """
    Compute PSNR for the patch of the reconstructed frame that corresponds
    to the given YOLO bounding box (coordinates in original video space).
    """
    model_h, model_w = model_size
    x1, y1, x2, y2 = [int(v) for v in box[:4]]

    # Map original-pixel coords → 256×256 model space
    scale_x = model_w / max(frame_w, 1)
    scale_y = model_h / max(frame_h, 1)

    px1 = max(0,       int(x1 * scale_x))
    py1 = max(0,       int(y1 * scale_y))
    px2 = min(model_w, int(x2 * scale_x))
    py2 = min(model_h, int(y2 * scale_y))

    if px2 <= px1 or py2 <= py1:
        return None

    pred_patch   = (output_tensor[:, py1:py2, px1:px2] + 1) / 2
    target_patch = (target_tensor[:, py1:py2, px1:px2] + 1) / 2
    mse_val      = torch.mean((pred_patch - target_patch) ** 2).item()
    return psnr_park(mse_val)


# ──────────────────────────────────────────────────────────────────────────────
# Single-video inference (unchanged – for backward compat)
# ──────────────────────────────────────────────────────────────────────────────

def process_video(video_path, model_path):
    config = DummyConfig()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config.GPUS = device

    model = get_model(model_path, config, device)
    mse   = torch.nn.MSELoss(reduction='none')

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise Exception("Failed to open video")

    transform  = get_transform()
    all_frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        all_frames.append(image)
    cap.release()

    print(f"Total frames read: {len(all_frames)}")
    if len(all_frames) < config.DATA.NUM_INPUT_FRAMES:
        return []

    scores     = []
    num_frames = config.DATA.NUM_INPUT_FRAMES
    img_tensors = [transform(f).to(device) for f in all_frames]

    with torch.no_grad():
        for i in range(len(img_tensors) - num_frames + 1):
            window   = img_tensors[i:i + num_frames]
            target   = window[-1].unsqueeze(0)
            inp      = [x.unsqueeze(0) for x in window[:-1]]
            output   = model(inp)
            mse_imgs = torch.mean(mse((output[0] + 1) / 2,
                                      (target[0] + 1) / 2)).item()
            psnr     = psnr_park(mse_imgs)
            scores.append(psnr)
            print(f"Frame {i + num_frames} PSNR: {psnr:.2f}")

    return scores


# ──────────────────────────────────────────────────────────────────────────────
# Anomaly class definition
# ──────────────────────────────────────────────────────────────────────────────

# YOLO class IDs that are ANOMALOUS in a pedestrian-only area.
# Persons (class 0) are always considered normal.
VEHICLE_CLASSES = {1, 2, 3, 5, 7}   # bicycle, car, motorcycle, bus, truck


# ──────────────────────────────────────────────────────────────────────────────
# Dual-camera streaming inference
# ──────────────────────────────────────────────────────────────────────────────

def process_dual_video_stream(video_path_A, video_path_B, model_path):
    """
    Generator: yields (frame_idx, psnr_A, psnr_B, track_results, anomaly_flags)
    for every processed window.

    Anomaly rule (class-based, deterministic)
    -----------------------------------------
    Any YOLO-detected object whose class is in VEHICLE_CLASSES
    (bicycle, car, motorcycle, bus, truck) is flagged as anomalous because
    vehicles should not appear in a pedestrian-only area.
    Persons (class 0) are NEVER flagged.

    The global frame PSNR is still computed and sent for the live chart.
    """
    config = DummyConfig()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config.GPUS = device

    model = get_model(model_path, config, device)
    mse   = torch.nn.MSELoss(reduction='none')

    cap_A = cv2.VideoCapture(video_path_A)
    cap_B = cv2.VideoCapture(video_path_B)

    tracker   = MulticamTracker()
    transform = get_transform()

    window_A   = []
    window_B   = []
    num_frames = config.DATA.NUM_INPUT_FRAMES
    frame_idx  = 0

    while True:
        ret_A, frame_A = cap_A.read()
        ret_B, frame_B = cap_B.read()

        if not ret_A or not ret_B:
            break

        frame_idx += 1

        # ── Tracking & ReID ────────────────────────────────────────────
        track_results = tracker.process_frames(frame_A, frame_B)

        # ── Prepare HSTforU input tensors ──────────────────────────────
        img_A = Image.fromarray(cv2.cvtColor(frame_A, cv2.COLOR_BGR2RGB))
        img_B = Image.fromarray(cv2.cvtColor(frame_B, cv2.COLOR_BGR2RGB))

        window_A.append(transform(img_A).to(device))
        window_B.append(transform(img_B).to(device))

        psnr_A, psnr_B = None, None
        anomaly_flags  = {'A': [], 'B': []}

        if len(window_A) == num_frames:
            target_A = window_A[-1].unsqueeze(0)
            target_B = window_B[-1].unsqueeze(0)

            inp_A = [x.unsqueeze(0) for x in window_A[:-1]]
            inp_B = [x.unsqueeze(0) for x in window_B[:-1]]

            with torch.no_grad():
                out_A = model(inp_A)
                out_B = model(inp_B)

                # ── Global frame PSNR (used for the live chart only) ───
                mse_A  = torch.mean(mse(
                    (out_A[0] + 1) / 2, (target_A[0] + 1) / 2)).item()
                mse_B  = torch.mean(mse(
                    (out_B[0] + 1) / 2, (target_B[0] + 1) / 2)).item()
                psnr_A = psnr_park(mse_A)
                psnr_B = psnr_park(mse_B)

                # ── Class-based per-box anomaly flags ─────────────────
                # Vehicles (bike/car/motorcycle/bus/truck) in a pedestrian
                # area are anomalous.  Persons (class 0) are never flagged.
                for i, cls in enumerate(track_results['cls_A']):
                    if cls in VEHICLE_CLASSES:
                        anomaly_flags['A'].append(i)

                for i, cls in enumerate(track_results['cls_B']):
                    if cls in VEHICLE_CLASSES:
                        anomaly_flags['B'].append(i)

            print(
                f"Frame {frame_idx:05d} | "
                f"PSNR A: {psnr_A:6.2f} | B: {psnr_B:6.2f} | "
                f"Anom A: {anomaly_flags['A']} | B: {anomaly_flags['B']}"
            )
            yield frame_idx, psnr_A, psnr_B, track_results, anomaly_flags

            # ── Stride optimisation: skip 5 frames ────────────────────
            window_A.clear()
            window_B.clear()
            for _ in range(5):
                ret_A, _ = cap_A.read()
                ret_B, _ = cap_B.read()
                if not ret_A or not ret_B:
                    break
                frame_idx += 1

    cap_A.release()
    cap_B.release()
