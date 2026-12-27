import pytest
import torch

from application.attention import SdpaAttention, make_attention, plug_attention
from application.network import build_network, load_weights, resample_pos_embed, segment, sequence_lengths

from .conftest import needs_eomt


def test_resampling_keeps_the_shape_contract_and_is_identity_on_the_same_grid():
    pos = torch.randn(1, 4 * 8, 5)
    assert resample_pos_embed(pos, (4, 8), (4, 8)).shape == pos.shape
    torch.testing.assert_close(resample_pos_embed(pos, (4, 8), (4, 8)), pos, rtol=1e-5, atol=1e-5)
    assert resample_pos_embed(pos, (4, 8), (6, 2)).shape == (1, 12, 5)


def test_resampling_refuses_a_grid_that_does_not_match():
    with pytest.raises(ValueError):
        resample_pos_embed(torch.randn(1, 10, 5), (4, 8), (2, 2))


@needs_eomt
def test_plugged_attentions_do_not_change_the_prediction():
    torch.manual_seed(0)
    network = build_network("small", (128, 256), 19)
    x = torch.rand(1, 3, 128, 256)
    with torch.inference_mode():
        original = network(x)[0][-1]
        for attention in (SdpaAttention("math"), make_attention("naive")):
            plug_attention(network, attention)
            torch.testing.assert_close(network(x)[0][-1], original, rtol=1e-4, atol=1e-4)


@needs_eomt
def test_sequence_lengths_count_prefix_tokens_and_queries():
    network = build_network("small", (128, 256), 19)
    assert sequence_lengths(network) == (8 * 16 + 5, 8 * 16 + 5 + 200)


@needs_eomt
def test_weights_trained_at_another_size_load_with_a_resampled_position_embedding(tmp_path):
    torch.manual_seed(0)
    trained = build_network("small", (256, 256), 133)
    path = tmp_path / "weights.bin"
    torch.save({f"network.{k}": v for k, v in trained.state_dict().items()}, path)

    target = build_network("small", (128, 256), 19)
    load_weights(target, path, trained_img_size=(256, 256), load_class_head=False)
    assert target.encoder.backbone.pos_embed.shape == (1, 8 * 16, 384)
    torch.testing.assert_close(target.q.weight, trained.q.weight)
    assert segment(target, torch.rand(1, 3, 128, 256), (128, 256)).shape == (1, 128, 256)


@needs_eomt
def test_loading_fails_on_a_key_that_does_not_belong(tmp_path):
    network = build_network("small", (128, 128), 19)
    state = {f"network.{k}": v for k, v in network.state_dict().items()}
    state["network.surprise"] = torch.zeros(1)
    torch.save(state, tmp_path / "w.bin")
    with pytest.raises(ValueError):
        load_weights(network, tmp_path / "w.bin", trained_img_size=(128, 128))
