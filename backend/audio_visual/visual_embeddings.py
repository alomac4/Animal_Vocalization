"""M2 frozen generic visual comparator; not a trained animal ReID encoder.

Explicit local checkpoint only. This module is disconnected from serving and
persistent profiles; no download, arbitrary remote model code or enrollment.
"""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path


@dataclass(frozen=True)
class CropEmbedding:
    encoder_version: str
    values: tuple
    pixel_sha256: str
    width: int
    height: int
    evidence_kind: str = 'original_crop'


def cosine_similarity(left, right):
    if left.encoder_version != right.encoder_version or len(left.values) != len(right.values):
        raise ValueError('Incompatible visual embeddings')
    if not left.values or any(not math.isfinite(value) for value in (*left.values, *right.values)):
        raise ValueError('Invalid visual embedding')
    norm_left = math.sqrt(sum(value * value for value in left.values))
    norm_right = math.sqrt(sum(value * value for value in right.values))
    if not norm_left or not norm_right:
        raise ValueError('Zero visual embedding')
    # Similarity is not an identity probability.
    return max(-1.0, min(1.0, sum(a * b for a, b in zip(left.values, right.values)) / (norm_left * norm_right)))


class FrozenCropEncoder:
    dimension = 576

    def __init__(self, config):
        self.config = deepcopy(config)
        checkpoint = Path(config['checkpoint'])
        if not checkpoint.is_file() or checkpoint.stat().st_size > 12000000:
            raise ValueError('Visual checkpoint exceeds the small pilot budget')
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest != config['checkpoint_sha256']:
            raise ValueError('Visual checkpoint hash mismatch')
        import torch
        import torchvision
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
        if torchvision.__version__.split('+')[0] != '0.22.1':
            raise ValueError('Visual pilot requires the reviewed torchvision version')
        torch.set_num_threads(2)
        self.model = mobilenet_v3_small(weights=None).eval()
        self.model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        self.transform = MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()
        self.encoder_version = 'mobilenet-v3-small-pool576:torchvision0.22.1:' + digest + ':resize256-centercrop224-imagenet-rgb-v1'

    def encode(self, images, *, evidence_kind='original_crop'):
        if evidence_kind != 'original_crop':
            raise ValueError('Enhanced crops cannot supply original visual evidence')
        if not isinstance(images, (list, tuple)) or not 1 <= len(images) <= 8:
            raise ValueError('Visual pilot batches contain 1 to 8 original crops')
        import torch
        from PIL import Image
        originals, transformed, hashes = [], [], []
        for image in images:
            if (not isinstance(image, Image.Image) or image.width < 1 or image.height < 1
                    or image.width * image.height > 16 * 1024 * 1024):
                raise ValueError('Expected bounded decoded image crops')
            original = image.convert('RGB')
            originals.append(original)
            hashes.append(hashlib.sha256(f'{original.width}x{original.height}:RGB:'.encode() + original.tobytes()).hexdigest())
            transformed.append(self.transform(original))
        with torch.inference_mode():
            features = self.model.features(torch.stack(transformed))
            features = self.model.avgpool(features).flatten(1)
            norms = torch.linalg.vector_norm(features, dim=1, keepdim=True)
            if not torch.isfinite(features).all() or (norms <= 0).any():
                raise ValueError('Invalid visual model output')
            features = features / norms
        return [CropEmbedding(self.encoder_version, tuple(row.numpy().astype(float).tolist()), digest,
                              original.width, original.height)
                for row, digest, original in zip(features, hashes, originals)]
