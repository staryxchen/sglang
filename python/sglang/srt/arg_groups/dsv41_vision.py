"""Fixed configurable workload limits for eager V4.1 vision batches."""

from numbers import Integral

DEFAULT_DSV41_VISION_BATCH_MAX_PATCHES = 128 * 42 * 42


def _integer(value, name, *, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def max_dsv41_image_patches(model_config):
    """Upper bound after preprocessing, including very wide/tall images.

    The aligner grid obeys H * (W + 1) + 2 <= max_image_tokens.
    Each ViT axis is at most ``downsample_ratio`` times the aligner axis,
    hence ViT patches <= ratio**2 * (max_image_tokens - 3), with H >= 1.
    The configured aspect-ratio constraint may lower this bound further.
    """
    max_tokens = _integer(
        getattr(model_config, "vision_max_n_token", 1024),
        "vision_max_n_token",
        minimum=4,
    )
    ratio = _integer(
        getattr(model_config, "vision_downsample_ratio", 3),
        "vision_downsample_ratio",
        minimum=1,
    )
    return ratio * ratio * (max_tokens - 3)


def resolve_dsv41_vision_limits(model_config, mm_config):
    """Return ``(per_forward_patch_cap, tail_fill_target)`` at model startup.

    The cap bounds packed ViT work; it does not account for cached embeddings,
    collective buffers, model weights or all allocator/workspace overhead.
    Complete images remain indivisible, so even an explicit cap must admit
    the largest image supported by the preprocessing configuration.
    """
    image_bound = max_dsv41_image_patches(model_config)
    cap = mm_config.dsv41_vision_batch_max_patches
    cap = _integer(cap, "--dsv41-vision-batch-max-patches", minimum=1)
    if cap < image_bound:
        raise ValueError(
            f"--dsv41-vision-batch-max-patches={cap} cannot fit all images "
            f"allowed by preprocessing; explicitly set it to at least {image_bound}"
        )
    target = _integer(
        mm_config.dsv41_vision_target_patches_per_rank,
        "--dsv41-vision-target-patches-per-rank",
        minimum=0,
    )
    if target > cap:
        raise ValueError(
            f"--dsv41-vision-target-patches-per-rank={target} exceeds "
            f"--dsv41-vision-batch-max-patches={cap}"
        )
    return cap, target
