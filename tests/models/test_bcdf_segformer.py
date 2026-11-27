import torch

import segmentation_models_pytorch as smp
from segmentation_models_pytorch.decoders.bcdf_segformer.decoder import (
    BCDFSegformerDecoder,
    CrossBranchInteraction,
)
from segmentation_models_pytorch.encoders.bcdf_detail import BCDFDetailEncoder
from tests.models import base
from tests.utils import default_device


class TestBCDFSegformerModel(base.BaseModelTester):
    test_model_type = "bcdfsegformer"
    files_for_diff = [
        r"decoders/bcdf_segformer/",
        r"encoders/bcdf_detail.py",
        r"losses/bcdf_segformer.py",
        r"BCDF-SegFormer Docs/",
        r"base/",
    ]

    def test_in_channels_and_depth_and_out_classes(self):
        super().test_in_channels_and_depth_and_out_classes(
            in_channels=1,
            depth=5,
            classes=7,
        )

    def test_bcdf_forward_backward_and_boundary(self):
        model = smp.BCDFSegformer(
            encoder_name=self.test_encoder_name,
            encoder_weights=None,
            encoder_depth=5,
            classes=7,
            return_boundary_logits=True,
        ).to(default_device)
        sample = torch.rand(1, 3, 64, 64, device=default_device)

        masks, boundary_logits = model(sample)
        self.assertEqual(masks.shape, (1, 7, 64, 64))
        self.assertEqual(boundary_logits.shape, (1, 1, 16, 16))

        masks.mean().backward()
        self.assertTrue(
            all(
                parameter.grad is None
                for parameter in model.decoder.boundary_block.parameters()
            )
        )

    def test_boundary_target(self):
        from segmentation_models_pytorch.decoders.bcdf_segformer.model import (
            make_boundary_target,
        )

        mask = torch.tensor(
            [[0, 0, 1], [0, 0, 1], [0, 1, 1]],
            dtype=torch.long,
        )
        target = make_boundary_target(mask)

        self.assertEqual(target.shape, (1, 1, 3, 3))
        self.assertEqual(target.dtype, torch.float32)
        self.assertTrue(target.sum() > 0)

    def test_boundary_target_connectivity_and_resize(self):
        from segmentation_models_pytorch.decoders.bcdf_segformer.model import (
            make_boundary_target,
        )

        mask = torch.tensor(
            [[[0, 0, 1], [0, 0, 1], [0, 1, 1]]],
            dtype=torch.long,
        )
        four = make_boundary_target(mask, connectivity="four")
        eight = make_boundary_target(mask, connectivity="eight")
        low = make_boundary_target(mask, target_size=(2, 2))

        self.assertTrue(torch.all(four <= 1))
        self.assertTrue(torch.all(eight >= four))
        self.assertEqual(low.shape, (1, 1, 2, 2))

    def test_boundary_target_ignore_label(self):
        from segmentation_models_pytorch.decoders.bcdf_segformer.model import (
            make_boundary_target,
        )

        mask = torch.tensor(
            [[[0, 255], [0, 255]]],
            dtype=torch.long,
        )
        target = make_boundary_target(mask)

        ignored_row = target[0, 0, :, 1]
        self.assertTrue(torch.all(ignored_row == 0))

    def test_detail_branch_spatial_stages(self):
        detail = smp.encoders.get_encoder(
            "bcdf_detail_b0",
            in_channels=3,
            depth=5,
            weights=None,
        )
        features = detail(torch.rand(1, 3, 64, 64))

        self.assertEqual(
            [feature.shape[-2:] for feature in features],
            [(64, 64), (32, 32), (16, 16), (8, 8), (4, 4), (2, 2)],
        )
        self.assertEqual(detail.stem[0].out_channels, 32)
        self.assertEqual(detail.out_channels, [3, 32, 64, 128, 256, 256])

    def test_cross_branch_interaction_shape(self):
        interaction = CrossBranchInteraction(channels=16).eval()
        semantic = torch.rand(1, 16, 8, 8)
        detail = torch.rand(1, 16, 8, 8)
        for gate in (
            interaction.semantic_to_detail,
            interaction.detail_to_semantic,
        ):
            final_conv = gate[1]
            torch.nn.init.zeros_(final_conv.weight)
            torch.nn.init.zeros_(final_conv.bias)

        captured = []
        hook = interaction.integration.register_forward_pre_hook(
            lambda _module, args: captured.append(args[0].detach())
        )

        result = interaction(semantic, detail)
        hook.remove()
        self.assertEqual(result.shape, semantic.shape)
        self.assertTrue(torch.isfinite(result).all())
        torch.testing.assert_close(captured[0][:, :16], semantic + 0.5 * detail)
        torch.testing.assert_close(captured[0][:, 16:], 1.5 * detail)

    def test_bidirectional_decoder_shapes(self):
        decoder = BCDFSegformerDecoder(
            encoder_channels=[3, 32, 64, 160, 256],
            encoder_depth=5,
            shared_channels=128,
        )
        semantic = [
            torch.rand(1, 3, 64, 64),
            torch.rand(1, 32, 16, 16),
            torch.rand(1, 64, 8, 8),
            torch.rand(1, 160, 4, 4),
            torch.rand(1, 256, 2, 2),
        ]
        detail = [
            torch.rand(1, 64, 16, 16),
            torch.rand(1, 128, 8, 8),
            torch.rand(1, 256, 4, 4),
            torch.rand(1, 256, 2, 2),
        ]

        refined, boundary = decoder(semantic, detail)
        self.assertEqual(refined.shape, (1, 128, 16, 16))
        self.assertEqual(boundary.shape, (1, 1, 16, 16))

    def test_invalid_detail_channels(self):
        with self.assertRaises(ValueError):
            BCDFDetailEncoder(
                out_channels=[3, 64, 128, 256],
                detail_channels=(64, 128, 256),
            )

    def test_invalid_decoder_depth(self):
        with self.assertRaises(ValueError):
            BCDFSegformerDecoder(
                encoder_channels=[3, 32, 64, 160, 256],
                encoder_depth=2,
            )

    def test_auxiliary_head_and_create_model(self):
        model = smp.create_model(
            "bcdfsegformer",
            encoder_name=self.test_encoder_name,
            encoder_weights=None,
            encoder_depth=5,
            classes=5,
            aux_params={
                "pooling": "avg",
                "classes": 4,
                "dropout": 0.0,
            },
        ).eval()
        sample = torch.rand(1, 3, 64, 64, device=default_device)

        masks, labels = model(sample)
        self.assertEqual(masks.shape, (1, 5, 64, 64))
        self.assertEqual(labels.shape, (1, 4))

    def test_registered_detail_encoder(self):
        detail_encoder = smp.encoders.get_encoder(
            "bcdf_detail_b0",
            in_channels=3,
            depth=5,
            weights=None,
        )
        features = detail_encoder(torch.rand(1, 3, 64, 64))

        self.assertEqual(
            [feature.shape[-2:] for feature in features],
            [
                (64, 64),
                (32, 32),
                (16, 16),
                (8, 8),
                (4, 4),
                (2, 2),
            ],
        )
        self.assertEqual(
            detail_encoder.out_channels,
            [3, 32, 64, 128, 256, 256],
        )

    def test_detail_encoder_depth(self):
        detail_encoder = smp.encoders.get_encoder(
            "bcdf_detail_b0",
            in_channels=3,
            depth=2,
            weights=None,
        )
        features = detail_encoder(torch.rand(1, 3, 64, 64))

        self.assertEqual(len(features), 3)
        self.assertEqual(detail_encoder.out_channels, [3, 32, 64])

    def test_requires_four_semantic_stages(self):
        with self.assertRaisesRegex(ValueError, "encoder_depth=5"):
            smp.BCDFSegformer(
                encoder_name="resnet18",
                encoder_weights=None,
                encoder_depth=3,
            )
