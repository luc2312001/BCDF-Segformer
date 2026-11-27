import torch

import segmentation_models_pytorch as smp
from segmentation_models_pytorch.decoders import make_boundary_target


def test_bcdf_loss_components_and_backward():
    criterion = smp.losses.BCDFSegformerLoss(
        lovasz_weight=0.5,
        boundary_weight=0.2,
        boundary_dice_weight=1.0,
        boundary_positive_weight=2.0,
        auxiliary_weight=0.1,
    )
    segmentation_logits = torch.randn(2, 3, 16, 16, requires_grad=True)
    boundary_logits = torch.randn(2, 1, 16, 16, requires_grad=True)
    semantic_target = torch.tensor([[[0, 1], [2, 0]]] * 2)
    semantic_target = torch.nn.functional.interpolate(
        semantic_target[:, None].float(),
        size=(16, 16),
        mode="nearest",
    ).squeeze(1).long()

    auxiliary_logits = torch.randn(2, 3, 8, 8, requires_grad=True)
    loss = criterion(
        segmentation_logits,
        boundary_logits,
        semantic_target,
        auxiliary_logits=auxiliary_logits,
    )

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert segmentation_logits.grad is not None
    assert boundary_logits.grad is not None
    assert auxiliary_logits.grad is not None


def test_bcdf_loss_explicit_boundary_and_ignore_index():
    criterion = smp.BCDFSegformerLoss(ignore_index=255)
    segmentation_logits = torch.randn(1, 3, 8, 8)
    boundary_logits = torch.randn(1, 1, 8, 8)
    target = torch.tensor([[[0, 255], [1, 2]]])
    target = torch.nn.functional.interpolate(
        target[:, None].float(),
        size=(8, 8),
        mode="nearest",
    ).squeeze(1).long()
    boundary_target = torch.randint(0, 2, (1, 1, 8, 8)).float()

    loss = criterion(
        segmentation_logits,
        boundary_logits,
        target,
        boundary_target=boundary_target,
    )

    assert torch.isfinite(loss)


def test_boundary_target_uses_max_pool_downsampling():
    mask = torch.zeros(1, 4, 4, dtype=torch.long)
    mask[:, :, 2:] = 1

    full_target = make_boundary_target(mask)
    pooled_target = make_boundary_target(mask, target_size=(1, 1))

    assert full_target.sum() > 0
    assert torch.equal(pooled_target, torch.ones_like(pooled_target))


def test_boundary_loss_ignores_fully_ignored_blocks():
    criterion = smp.BCDFSegformerLoss(ignore_index=255)
    segmentation_logits = torch.randn(1, 3, 4, 4, requires_grad=True)
    boundary_logits = torch.randn(1, 1, 2, 2, requires_grad=True)
    semantic_target = torch.tensor(
        [[
            [0, 0, 255, 255],
            [0, 0, 255, 255],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
        ]]
    )

    loss = criterion(segmentation_logits, boundary_logits, semantic_target)
    loss.backward()

    assert torch.isfinite(loss)
    assert boundary_logits.grad[0, 0, 0, 1] == 0
