"""Shared image admission policy for clients, the gateway and worker adapters.

This file has no package or device dependencies. Ship it unchanged with each
adapter. The encoder owns the actual grid and the tokenizer owns prompt length.
"""

MIB = 1024**2
MAX_BODY_BYTES = 128 * MIB
MAX_IMAGE_BYTES = 16 * MIB
MAX_IMAGE_PIXELS = 16_000_000
MAX_REQUEST_PIXELS = 128_000_000
MAX_IMAGE_TOKENS = 4096
# The decoder and the patcher can allocate more than the source bitmap.
MAX_DECODED_BYTES = 512 * MIB
FORMATS = ("png", "jpeg")


def image_policy():
    return dict(
        version=1,
        max_tokens_per_image=MAX_IMAGE_TOKENS,
        max_request_bytes=MAX_BODY_BYTES,
        max_image_bytes=MAX_IMAGE_BYTES,
        max_image_pixels=MAX_IMAGE_PIXELS,
        max_request_pixels=MAX_REQUEST_PIXELS,
        max_decoded_bytes=MAX_DECODED_BYTES,
        max_images=None,
        formats=list(FORMATS),
        context="prompt_and_output",
    )


class ImageBudget:
    """Reject before allocating the next bitmap. Every placement uses space."""

    def __init__(self):
        self.pixels = self.decoded = self.encoded = 0

    def add(self, size, width, height):
        if not 0 < size <= MAX_IMAGE_BYTES:
            raise ValueError("Each image must be nonempty and at most 16 MiB.")
        if min(width, height) < 1 or width * height > MAX_IMAGE_PIXELS:
            raise ValueError("An image exceeds the 16 megapixel limit.")
        self.pixels += width * height
        if self.pixels > MAX_REQUEST_PIXELS:
            raise ValueError("Images exceed the 128 megapixel request limit.")
        self.encoded += 4 * ((size + 2) // 3)
        if self.encoded > MAX_BODY_BYTES:
            raise ValueError("Base64 images exceed the 128 MiB request limit.")
        # Account for RGBA decoding, including padding to a complete patch.
        self.decoded += 4 * ((width + 31) // 32 * 32) * ((height + 31) // 32 * 32)
        if self.decoded > MAX_DECODED_BYTES:
            raise ValueError("Images exceed the decoded memory budget.")


def output_room(prompt, requested, window):
    if not 0 < prompt < window or requested < 1:
        raise ValueError("The prompt must leave room for a reply.")
    return min(requested, window - prompt)


def validate_catalog(models):
    """Fail a swap check if an active vision route has drifted from the contract."""
    workers = []
    for model in models:
        info = model.get("webos", model.get("worker_group", {}))
        if not info.get("vision") or info.get("maintenance"):
            continue
        name = model["id"]
        if info.get("image_policy") != image_policy():
            raise ValueError(f"{name} has a missing or incompatible image policy.")
        window = info.get("native_context_tokens", info.get("context_tokens"))
        if type(window) is not int or window < 2:
            raise ValueError(f"{name} has no usable context window.")
        workers.append(name)
    if not workers:
        raise ValueError("The catalog has no active vision workers.")
    return workers
