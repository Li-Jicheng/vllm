# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ColModernVBert's multimodal preprocessing."""

import pytest
from PIL import Image

from vllm.multimodal import MULTIMODAL_REGISTRY

from ...utils import build_model_context

MODEL_ID = "ModernVBERT/colmodernvbert-merged"


@pytest.mark.parametrize(
    ("width", "height"),
    [
        (1130, 810),  # 12 split tiles + 1 global image
        (1020, 348),  # 8 split tiles + 1 global image
        (512, 512),  # 16 split tiles + 1 global image
    ],
)
@pytest.mark.parametrize("num_images", [1, 2])
def test_colmodernvbert_processing_matches_hf(width, height, num_images):
    ctx = build_model_context(
        MODEL_ID,
        limit_mm_per_prompt={"image": num_images},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    hf_processor = processor.info.get_hf_processor()

    images = [
        Image.new("RGB", (width, height), color=(i * 60, 100, 150))
        for i in range(num_images)
    ]
    prompt = "<image>Describe the image." * num_images
    mm_data = {"image": images}

    processed_inputs = processor(
        prompt,
        mm_items=processor.info.parse_mm_data(mm_data),
        hf_processor_mm_kwargs={},
    )
    hf_inputs = hf_processor(
        text=prompt,
        images=images,
        **processor.info.ctx.get_merged_mm_kwargs({}),
    )

    # The prompt layout, including the Idefics3 structural tokens and [CLS],
    # must match the checkpoint's Idefics3Processor.
    prompt_token_ids = processed_inputs["prompt_token_ids"]
    assert prompt_token_ids == hf_inputs["input_ids"][0]
    cls_token_id = ctx.get_hf_config().text_config.cls_token_id
    assert prompt_token_ids[0] == cls_token_id

    num_patches = [
        processor.info.get_num_patches(
            image_width=image.width,
            image_height=image.height,
            processor=hf_processor,
            mm_kwargs={},
        )
        for image in images
    ]
    assert sum(num_patches) > num_images  # splitting is enabled
    assert prompt_token_ids.count(hf_processor.image_token_id) == (
        sum(num_patches) * hf_processor.image_seq_len
    )

    image_items = processed_inputs["mm_kwargs"]["image"]
    assert len(image_items) == num_images
    for item, expected_patches in zip(image_items, num_patches):
        assert item is not None
        assert int(item["num_patches"].data.item()) == expected_patches
        assert item["pixel_values"].data.shape[0] == expected_patches


def test_colmodernvbert_do_image_splitting_override():
    ctx = build_model_context(
        MODEL_ID,
        mm_processor_kwargs={"do_image_splitting": False},
        limit_mm_per_prompt={"image": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    hf_processor = processor.info.get_hf_processor()
    image = Image.new("RGB", (1130, 810), color=(120, 140, 160))
    prompt = "<image>Describe the image."

    processed_inputs = processor(
        prompt,
        mm_items=processor.info.parse_mm_data({"image": [image]}),
        hf_processor_mm_kwargs={},
    )
    hf_inputs = hf_processor(text=prompt, images=[image])

    assert processed_inputs["prompt_token_ids"] == hf_inputs["input_ids"][0]
    assert (
        processed_inputs["prompt_token_ids"].count(hf_processor.image_token_id)
        == hf_processor.image_seq_len
    )
    assert processed_inputs["mm_kwargs"]["image"][0]["pixel_values"].data.shape[0] == 1
