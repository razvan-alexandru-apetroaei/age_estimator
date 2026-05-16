from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image

from dataset import INFERENCE_TRANSFORMS, AGE_GROUPS
from detector import DetectedFace, detect_faces
from model import load_model


class AgePredictor:
    def __init__(self, weights_path: str, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model = load_model(weights_path, device=device)

    @torch.no_grad()
    def predict_faces(self, faces: List[DetectedFace]) -> List[Tuple[float, str]]:
        """Returns list of (age_float, age_group_str) for each face."""
        if not faces:
            return []
        batch = torch.stack([INFERENCE_TRANSFORMS(f.image) for f in faces]).to(self.device)
        pred_ages, pred_groups = self.model(batch)
        results = []
        for age, group_logits in zip(pred_ages.cpu(), pred_groups.cpu()):
            group_idx = group_logits.argmax().item()
            results.append((float(age.clamp(1, 116)), AGE_GROUPS[group_idx]))
        return results

    def predict_pil(self, image: Image.Image) -> List[Tuple[DetectedFace, float, str]]:
        """Convenience: detect faces in a PIL image, return predictions."""
        import numpy as np
        import cv2
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        faces = detect_faces(frame)
        predictions = self.predict_faces(faces)
        return list(zip(faces, [p[0] for p in predictions], [p[1] for p in predictions]))
