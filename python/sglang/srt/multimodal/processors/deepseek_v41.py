"""DeepSeek-V4.1 image preprocessing, preserving raw token IDs for Engram.

With the multimodal preprocess cache enabled (``--mm-preprocess-cache-size-mb``,
default ``auto_mm_preprocess_cache_size_mb``), each image is resolved through
``MediaArtifactCacheMixin``: an image whose bytes were seen before (multi-turn
requests resend their history images) skips decoding, resizing, patchify and the
feature hash; the item identity (hash, pad value) is the one the uncached path
computes. With the cache disabled the original per-request path is unchanged.
"""

import asyncio
import logging
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalProcessorOutput,
)
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.srt.multimodal.cache import resolve_multimodal_item_hash
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    GPU_PLAN_KEY,
    image_token_types,
    patchify_image,
    patchify_image_rust,
    prepare_image_gpu,
)
from sglang.srt.multimodal.dsv41.cache_identity import (
    IMAGE_CACHE_IDENTITY_VERSION,
    image_cache_namespace,
)
from sglang.srt.multimodal.media_artifacts import (
    MediaArtifactCacheMixin,
    MediaArtifactInput,
)
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    MultimodalSpecialTokens,
)
from sglang.srt.runtime_context import get_mm
from sglang.srt.rust_extensions import load_rust_extension

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeepseekV41ImageArtifact:
    """Prompt-independent V4.1 preprocessing result of one image.

    ``feature`` is the CPU patch tensor (cpu / rust backends) or the CPU pixel
    tensor that the model resizes on device (gpu backend). ``model_specific_data``
    carries the grid and preprocessing metadata that ``MultimodalDataItem`` needs.
    """

    content_digest: str
    artifact_key: str
    feature_hash: int
    feature: Optional[torch.Tensor]
    model_specific_data: dict[str, Any]
    n_llm_h: int
    n_llm_w: int

    @property
    def has_feature(self) -> bool:
        return self.feature is not None

    def cache_value(self) -> "DeepseekV41ImageArtifact":
        """Keep CPU tensors; never retain a CUDA tensor in the host cache."""
        if self.feature is None or self.feature.device.type == "cpu":
            return self
        return replace(self, feature=None)

    def cache_size_items(self) -> tuple:
        return (
            self.content_digest,
            self.artifact_key,
            self.feature_hash,
            self.feature,
            self.model_specific_data,
        )


class DeepseekV41ImageProcessor(MediaArtifactCacheMixin, BaseMultimodalProcessor):
    models = [DeepseekV4ForCausalLM]
    preserve_processor_input_ids = True
    prefer_tokenized_input = True
    supports_flexkv_offset_padding = True
    gpu_image_decode = False
    artifact_modality = Modality.IMAGE
    # Service-wide host-memory budget of the preprocess cache, split across tokenizer
    # workers (base_processor). A V4.1 patch tensor is about 4 MB (300 recorded
    # images: mean 3.9 MB, p90 5.3 MB), so 4096 MiB keeps about 260 images per worker
    # with 4 workers. --mm-preprocess-cache-size-mb overrides it; 0 disables the cache.
    auto_mm_preprocess_cache_size_mb = 4096

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        self.preprocess_backend = "cpu"
        self.cpu_patchify = patchify_image
        backend = get_mm().image_processor_backend
        if backend == "pil" or get_mm().disable_fast_image_processor:
            self.preprocess_backend = "cpu"
        elif envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.get():
            self.preprocess_backend = "gpu"
        elif backend == "auto":
            # Resolved before super().__init__(), which fingerprints the backend;
            # a load failure falls back to PIL, later image errors do not.
            try:
                extension = load_rust_extension(
                    "sglang.srt.rust_extensions._multimodal"
                )
                resize_patchify = extension.dsv41.resize_patchify
            except (ImportError, OSError, RuntimeError, AttributeError) as error:
                logger.warning(
                    "V4.1 Rust image processor unavailable; using PIL: %s", error
                )
            else:
                self.preprocess_backend = "rust"
                self.cpu_patchify = partial(
                    patchify_image_rust, resize_patchify=resize_patchify
                )
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        self.image_token_id = hf_config.image_token_id
        self.mm_tokens = MultimodalSpecialTokens(
            image_token=_processor.convert_ids_to_tokens(self.image_token_id),
            image_token_id=self.image_token_id,
        ).build(_processor)

    def preprocess_fingerprint_payload(self):
        payload = super().preprocess_fingerprint_payload()
        payload["dsv41_preprocess_backend"] = self.preprocess_backend
        payload["dsv41_image_cache_identity_version"] = IMAGE_CACHE_IDENTITY_VERSION
        # Every config value that changes the patch grid or the pixels.
        payload["dsv41_vision"] = {
            name: getattr(self.hf_config, name, None)
            for name in (
                "vision_patch_size",
                "vision_downsample_ratio",
                "vision_max_n_token",
                "vision_min_pixels",
                "vision_max_wh_ratio",
            )
        }
        return payload

    def _preprocess_image(self, image):
        """(feature, model_specific_data, n_llm_h, n_llm_w) of one decoded image."""
        plan = None
        if self.preprocess_backend == "gpu":
            feature, plan, lh, lw = prepare_image_gpu(image, self.hf_config)
            h = plan["height"] // plan["patch_size"]
            w = plan["width"] // plan["patch_size"]
        else:
            feature, h, w, lh, lw = self.cpu_patchify(image, self.hf_config)
        metadata = {
            "n_vit_h": h,
            "n_vit_w": w,
            "dsv41_image_cache_config": {
                "backend": self.preprocess_backend,
                "patch_size": self.hf_config.vision_patch_size,
                "downsample_ratio": self.hf_config.vision_downsample_ratio,
            },
        }
        if plan is not None:
            metadata[GPU_PLAN_KEY] = plan
        return feature, metadata, lh, lw

    def prepare_artifact_batch(
        self, entries: list[MediaArtifactInput], **_unused
    ) -> list[DeepseekV41ImageArtifact]:
        """Preprocess decoded cache misses; the result does not depend on the prompt."""
        artifacts = []
        for entry in entries:
            feature, metadata, lh, lw = self._preprocess_image(entry.media)
            # The same identity MultimodalDataItem.set_pad_value derives on the
            # uncached path: the hash of the CPU feature scoped by the grid and
            # preprocessing metadata. A hit reuses it, so turning the cache on or
            # off (or a rolling upgrade) never changes the Radix / FlexKV / embedding
            # keys of an image. Exception: with features kept on the device the
            # uncached path hashes the CUDA tensor with the GPU hash instead.
            feature_hash = resolve_multimodal_item_hash(
                feature=feature, namespace=image_cache_namespace(metadata)
            )
            artifacts.append(
                DeepseekV41ImageArtifact(
                    content_digest=entry.content_digest,
                    artifact_key=entry.artifact_key,
                    feature_hash=feature_hash,
                    feature=feature,
                    model_specific_data=metadata,
                    n_llm_h=lh,
                    n_llm_w=lw,
                )
            )
        return artifacts

    async def _run_preprocess_and_build_artifact_batch(self, entries):
        """Without a processor pool, preprocess misses in a thread, as the uncached
        path does with asyncio.to_thread, so the tokenizer event loop never blocks."""
        if self.mm_processor_executor is None:
            return await asyncio.to_thread(self.prepare_artifact_batch, entries)
        return await super()._run_preprocess_and_build_artifact_batch(entries)

    def compose_image_artifacts(self, ids, artifacts):
        """Expand each image placeholder in ``ids`` with its artifact's tokens."""
        if ids.count(self.image_token_id) != len(artifacts):
            raise ValueError("Image placeholders and images must match")
        images = iter(artifacts)
        tokens, items = [], []
        for token in ids:
            if token != self.image_token_id:
                tokens.append(token)
                continue
            artifact = next(images)
            feature = artifact.feature
            if self.keep_mm_features_on_device:
                feature = feature.to(torch.device("cuda", self.server_args.base_gpu_id))
            count = len(image_token_types(artifact.n_llm_h, artifact.n_llm_w))
            start = len(tokens)
            tokens.extend([self.image_token_id] * count)
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=feature,
                offsets=[(start, start + count - 1)],
                # one dict per request item; the cached artifact stays unchanged
                model_specific_data={
                    key: dict(value) if isinstance(value, dict) else value
                    for key, value in artifact.model_specific_data.items()
                },
            )
            item.set_hash(artifact.feature_hash)
            items.append(item)
        return MultimodalProcessorOutput(
            input_ids=tokens,
            mm_items=self._prepare_mm_items_for_transport(items),
            im_token_id=self.image_token_id,
        )

    async def process_mm_data_async(
        self, image_data, input_text, request_obj, *args, **kwargs
    ):
        if (
            self.mm_preprocess_cache.enabled
            and image_data
            and not any(self._is_preprocessed_input(item) for item in image_data)
        ):
            ids = (
                input_text
                if isinstance(input_text, list)
                else self._processor.encode(input_text)
            )
            if ids.count(self.image_token_id) != len(image_data):
                raise ValueError("Image placeholders and images must match")
            artifacts = await self.prepare_media_artifacts(
                image_data,
                content_hashes=getattr(request_obj, "mm_content_hashes", None),
            )
            return self.compose_image_artifacts(ids, artifacts)
        base = await self.load_mm_data(
            input_text, image_data=image_data, multimodal_tokens=self.mm_tokens
        )
        ids = (
            input_text
            if isinstance(input_text, list)
            else self._processor.encode(input_text)
        )
        if ids.count(self.image_token_id) != len(base.images):
            raise ValueError("Image placeholders and images must match")
        images = iter(base.images)
        tokens, items = [], []
        for token in ids:
            if token != self.image_token_id:
                tokens.append(token)
                continue
            image = next(images)
            # the same preprocessing and metadata as the cached path (_preprocess_image)
            patches, metadata, lh, lw = await asyncio.to_thread(
                self._preprocess_image, image
            )
            if self.keep_mm_features_on_device:
                patches = patches.to(torch.device("cuda", self.server_args.base_gpu_id))
            count = len(image_token_types(lh, lw))
            start = len(tokens)
            tokens.extend([self.image_token_id] * count)
            items.append(
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=patches,
                    offsets=[(start, start + count - 1)],
                    model_specific_data=metadata,
                )
            )
        return MultimodalProcessorOutput(
            input_ids=tokens,
            mm_items=self._prepare_mm_items_for_transport(items),
            im_token_id=self.image_token_id,
        )
