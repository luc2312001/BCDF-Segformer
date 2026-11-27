import torch
import pytest

import segmentation_models_pytorch as smp
from segmentation_models_pytorch.decoders import make_boundary_target


def test_bcdf_segformer_forward_backward():
    model = smp.BCDFSegformer(
        encoder_name="mit_b0",
        encoder_weights=None,
        classes=19,
        return_boundary=True,
    ).eval()
    image = torch.rand(1, 3, 64, 64)

    segmentation, boundary = model(image)

    assert segmentation.shape == (1, 19, 64, 64)
    assert boundary.shape == (1, 1, 64, 64)
    assert torch.isfinite(segmentation).all()
    assert torch.isfinite(boundary).all()

    segmentation.mean().backward()


def test_boundary_target_ignore_label():
    mask = torch.tensor(
        [[[0, 0, 1], [0, 255, 1], [0, 1, 1]]],
        dtype=torch.long,
    )

    target = make_boundary_target(mask, ignore_index=255)

    assert target.shape == (1, 1, 3, 3)
    assert target.dtype == torch.float32
    assert target.sum() > 0
    assert target[0, 0, 1, 1] == 0


def test_bcdf_segformer_auxiliary_output():
    model = smp.BCDFSegformer(
        encoder_name="mit_b0",
        encoder_weights=None,
        classes=7,
        aux_params={"pooling": "avg", "classes": 5, "dropout": 0.0},
    ).eval()
    segmentation, labels = model(torch.rand(1, 3, 64, 64))

    assert segmentation.shape == (1, 7, 64, 64)
    assert labels.shape == (1, 5)


def test_boundary_target_modes():
    mask = torch.tensor([[[0, 0, 1], [0, 0, 1], [0, 1, 1]]])

    four = make_boundary_target(mask, connectivity="four")
    eight = make_boundary_target(mask, connectivity="eight")
    resized = make_boundary_target(mask, target_size=(2, 2))

    assert torch.all(four <= 1)
    assert torch.all(eight >= four)
    assert resized.shape == (1, 1, 2, 2)


@pytest.mark.parametrize("connectivity", ["none", "", "diagonal"])
def test_boundary_target_rejects_unknown_connectivity(connectivity):
    with pytest.raises(ValueError):
        make_boundary_target(
            torch.zeros(1, 1, 4, 4, dtype=torch.long),
            connectivity=connectivity,
        )


def test_create_model_registration():
    model = smp.create_model(
        "bcdfsegformer",
        encoder_name="mit_b0",
        encoder_weights=None,
        classes=3,
    )

    assert isinstance(model, smp.BCDFSegformer)
