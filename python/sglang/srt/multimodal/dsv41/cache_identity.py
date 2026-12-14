"""Geometry-aware identity shared by V4.1 embedding and KV caches."""

import hashlib
import json
from numbers import Integral


IMAGE_CACHE_IDENTITY_VERSION = 2


def image_cache_namespace(metadata):
    """Scope a V4.1 feature hash to its spatial interpretation.

    Equal flattened patches can describe different 2D grids. GPU preprocessing
    also retains raw pixels, so its resize/padding plan affects the embedding
    even when those pixels and the final grid agree. Offsets are deliberately
    excluded: moving an identical image within a prompt must preserve identity.

    Items without V4.1 grid metadata keep the generic hashing behavior.
    """
    if "n_vit_h" not in metadata and "n_vit_w" not in metadata:
        return None

    grid = []
    for name in ("n_vit_h", "n_vit_w"):
        value = metadata.get(name)
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"V4.1 image cache requires a positive integer {name}")
        grid.append(int(value))

    payload = {
        "schema": f"dsv41-image-v{IMAGE_CACHE_IDENTITY_VERSION}",
        "vit_grid": grid,
        "preprocess": metadata.get("dsv41_image_cache_config"),
        "gpu_plan": metadata.get("dsv41_gpu_plan"),
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return "sha256:" + hashlib.sha256(encoded).hexdigest()
