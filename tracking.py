# =============================================================================
# Multi-Camera Anomaly Detection System — Tracking & ReID Module
# Authors  : Anshu Kumar [IIT2023107], Sunny Garg [IIT2023108],
#            Divyansh Aggarwal [IIT2023111]
# Institute: Indian Institute of Technology
# =============================================================================
import torch
import torchvision.transforms as T
import torchvision.models as models
from ultralytics import YOLO
from typing import List
import cv2
import numpy as np
from PIL import Image

try:
    from scipy.optimize import linear_sum_assignment
    _SCIPY_AVAILABLE = True
except ImportError:
    _SCIPY_AVAILABLE = False
    print("Warning: scipy not found. Falling back to greedy ReID matching. "
          "Install with: pip install scipy")


# YOLO class indices we care about
# 0=person, 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck
DETECT_CLASSES = [0, 1, 2, 3, 5, 7]

# Cosine similarity threshold for accepting a ReID match between cameras.
# Lower than 0.8 because viewing angles differ between cameras.
REID_SIM_THRESHOLD = 0.45


class MulticamTracker:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # YOLOv8 – detect persons, bikes, cars, motorcycles, buses, trucks
        self.yolo = YOLO('yolov8n.pt')

        # ResNet50 feature extractor for appearance-based ReID
        resnet = models.resnet50(pretrained=True)
        self.reid_model = torch.nn.Sequential(
            *(list(resnet.children())[:-1])
        ).to(self.device)
        self.reid_model.eval()

        # Standard person-ReID transform (tall crop 256×128)
        self.transform = T.Compose([
            T.Resize((256, 128)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
        ])

        # Persistent track-ID counter shared across frames
        self._next_track_id = 0
        # track_id_A[box_idx] → stable integer ID (refreshed each frame)
        self._track_ids_A: List[int] = []
        self._track_ids_B: List[int] = []

    # ------------------------------------------------------------------
    # Embedding extraction
    # ------------------------------------------------------------------
    def get_embeddings(self, frame: np.ndarray, boxes: np.ndarray):
        """Return L2-normalised ResNet50 feature vectors for each box."""
        embeddings = []
        for box in boxes:
            x1, y1, x2, y2 = map(int, box[:4])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)

            if x2 <= x1 or y2 <= y1:
                embeddings.append(torch.zeros(2048, device=self.device))
                continue

            crop = frame[y1:y2, x1:x2]
            crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            tensor = self.transform(crop_pil).unsqueeze(0).to(self.device)

            with torch.no_grad():
                feat = self.reid_model(tensor)      # [1, 2048, 1, 1]
                feat = feat.view(-1)                # [2048]
                feat = torch.nn.functional.normalize(feat, p=2, dim=0)
            embeddings.append(feat)
        return embeddings

    # ------------------------------------------------------------------
    # Hungarian-algorithm ReID matching
    # ------------------------------------------------------------------
    def _match_hungarian(self, emb_A, emb_B):
        """
        Optimal 1:1 matching using the Hungarian algorithm.

        Returns list of (idx_A, idx_B, similarity_score) tuples where
        similarity >= REID_SIM_THRESHOLD.
        """
        if not emb_A or not emb_B:
            return []

        tensor_A = torch.stack(emb_A)           # [nA, 2048]
        tensor_B = torch.stack(emb_B)           # [nB, 2048]
        sim_matrix = torch.matmul(tensor_A, tensor_B.T).cpu().numpy()  # [nA, nB]

        if _SCIPY_AVAILABLE:
            # Minimise negative similarity → maximise similarity
            cost_matrix = -sim_matrix
            row_idx, col_idx = linear_sum_assignment(cost_matrix)
        else:
            # Greedy fallback: each row picks its best column (not 1:1)
            row_idx = list(range(len(emb_A)))
            col_idx = [int(np.argmax(sim_matrix[i])) for i in row_idx]

        matches = []
        for i, j in zip(row_idx, col_idx):
            score = float(sim_matrix[i, j])
            if score >= REID_SIM_THRESHOLD:
                matches.append((int(i), int(j), round(score, 3)))

        return matches

    # ------------------------------------------------------------------
    # Main per-frame processing entry point
    # ------------------------------------------------------------------
    def process_frames(self, frame_A: np.ndarray, frame_B: np.ndarray) -> dict:
        # ── YOLO detection ──────────────────────────────────────────────
        res_A = self.yolo(frame_A, verbose=False, classes=DETECT_CLASSES)
        res_B = self.yolo(frame_B, verbose=False, classes=DETECT_CLASSES)

        boxes_A  = res_A[0].boxes.xyxy.cpu().numpy()      # [N, 4]
        boxes_B  = res_B[0].boxes.xyxy.cpu().numpy()
        cls_A    = res_A[0].boxes.cls.cpu().numpy().astype(int)   # class per box
        cls_B    = res_B[0].boxes.cls.cpu().numpy().astype(int)
        conf_A   = res_A[0].boxes.conf.cpu().numpy()
        conf_B   = res_B[0].boxes.conf.cpu().numpy()

        # ── ReID embeddings ─────────────────────────────────────────────
        emb_A = self.get_embeddings(frame_A, boxes_A) if len(boxes_A) > 0 else []
        emb_B = self.get_embeddings(frame_B, boxes_B) if len(boxes_B) > 0 else []

        # ── Hungarian matching ──────────────────────────────────────────
        matches = self._match_hungarian(emb_A, emb_B)   # [(i, j, score), ...]

        # ── Build stable track IDs ──────────────────────────────────────
        # Every box that appears in Cam A that matched a Cam B box shares
        # one track ID; unmatched boxes get their own fresh IDs.
        matched_A = {m[0]: m[1] for m in matches}  # idxA → idxB
        matched_B = {m[1]: m[0] for m in matches}  # idxB → idxA

        ids_A, ids_B = [], []
        pair_id_map = {}   # idxB → shared track id (populated as we process A)

        for i in range(len(boxes_A)):
            if i in matched_A:
                tid = self._next_track_id
                self._next_track_id += 1
                pair_id_map[matched_A[i]] = tid
                ids_A.append(tid)
            else:
                ids_A.append(self._next_track_id)
                self._next_track_id += 1

        for j in range(len(boxes_B)):
            if j in pair_id_map:
                ids_B.append(pair_id_map[j])
            else:
                ids_B.append(self._next_track_id)
                self._next_track_id += 1

        self._track_ids_A = ids_A
        self._track_ids_B = ids_B

        return {
            'boxes_A':  boxes_A.tolist(),
            'boxes_B':  boxes_B.tolist(),
            'cls_A':    cls_A.tolist(),
            'cls_B':    cls_B.tolist(),
            'conf_A':   conf_A.tolist(),
            'conf_B':   conf_B.tolist(),
            'matches':  [(m[0], m[1]) for m in matches],   # keep legacy (i,j) format
            'match_scores': [m[2] for m in matches],       # similarity scores
            'ids_A':    ids_A,
            'ids_B':    ids_B,
        }
