# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ColModernVBERT multimodal late-interaction model.

ColModernVBERT combines SigLIP vision encoder + ModernBERT text encoder
with a pixel shuffle connector and ColBERT-style 128-dim per-token
embeddings for visual document retrieval.
"""

import pytest
import torch

from vllm.entrypoints.pooling.scoring.utils import compute_maxsim_score

MODEL_NAME = "ModernVBERT/colmodernvbert-merged"
COLBERT_DIM = 128
DTYPE = "half"
PAGE_PROMPT = "User:<image>Describe the image.<end_of_utterance>\nAssistant:"


@pytest.fixture(scope="module")
def colmodernvbert_model(vllm_runner):
    with vllm_runner(
        MODEL_NAME,
        runner="pooling",
        dtype=DTYPE,
        enforce_eager=True,
    ) as vllm_model:
        yield vllm_model


# -----------------------------------------------------------------------
# Text-only tests
# -----------------------------------------------------------------------


def test_colmodernvbert_text_token_embed(colmodernvbert_model):
    """Text query produces per-token embeddings with shape (seq_len, 128)."""
    outputs = colmodernvbert_model.token_embed(["What is machine learning?"])

    assert len(outputs) == 1
    emb = torch.tensor(outputs[0])
    assert emb.dim() == 2
    assert emb.shape[1] == COLBERT_DIM
    assert emb.shape[0] > 1


def test_colmodernvbert_text_relevance_ordering(colmodernvbert_model):
    """Relevant documents score higher than irrelevant ones."""
    query = "What is machine learning?"
    documents = [
        "Machine learning is a subset of artificial intelligence.",
        "The weather in Paris is mild in spring.",
    ]

    scores = colmodernvbert_model.score(query, documents)

    assert len(scores) == 2
    assert scores[0] > scores[1], "ML doc should score higher than weather doc"


def test_colmodernvbert_text_late_interaction(colmodernvbert_model):
    """MaxSim scoring via vLLM matches manual computation."""
    query = "What is the capital of France?"
    doc = "The capital of France is Paris."

    q_out = colmodernvbert_model.token_embed([query])
    d_out = colmodernvbert_model.token_embed([doc])

    q_emb = torch.tensor(q_out[0])
    d_emb = torch.tensor(d_out[0])
    manual_score = compute_maxsim_score(q_emb, d_emb).item()

    vllm_scores = colmodernvbert_model.score(query, doc)

    assert len(vllm_scores) == 1
    assert vllm_scores[0] == pytest.approx(manual_score, rel=0.01)


# -----------------------------------------------------------------------
# Image tests
# -----------------------------------------------------------------------


def test_colmodernvbert_image_token_embed(colmodernvbert_model, image_assets):
    """Image input produces per-token embeddings including vision tokens."""
    image = image_assets[0].pil_image
    inputs = colmodernvbert_model.get_inputs(
        [PAGE_PROMPT],
        images=[image],
    )
    req_outputs = colmodernvbert_model.llm.encode(
        inputs,
        pooling_task="token_embed",
    )
    outputs = [req_output.outputs.data for req_output in req_outputs]

    assert len(outputs) == 1
    emb = torch.tensor(outputs[0])
    assert emb.dim() == 2
    assert emb.shape[1] == COLBERT_DIM

    tokenizer = colmodernvbert_model.llm.get_tokenizer()
    prompt_ids = req_outputs[0].prompt_token_ids
    image_tokens = prompt_ids.count(tokenizer.convert_tokens_to_ids("<image>"))
    fake_image_token_id = tokenizer.convert_tokens_to_ids("<fake_token_around_image>")
    assert fake_image_token_id in prompt_ids
    assert image_tokens >= 64
    assert image_tokens % 64 == 0
    assert emb.shape[0] == len(prompt_ids)
