# Frozen visual encoder

This directory holds the unmodified DINOv2 ViT-S/14 parameters released by Meta AI. Copyright Meta Platforms, Inc. and affiliates. Released under the [Apache License 2.0](LICENSE.txt).

- [Official project](https://github.com/facebookresearch/dinov2)
- [Original checkpoint](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth)
- Expected filename `dinov2_vits14_pretrain.pth`
- File size 88,283,115 bytes. Parameter tensors contain 88,226,304 bytes.
- SHA-256 `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`

The small update omits this file. The first transfer prediction or retraining request downloads it automatically. Both downloaded and bundled copies are verified before loading. The local inference implementation in `src/models/dino.py` uses only the CLS token. It loads the weights with PyTorch's restricted weights-only loader and does not execute remote repository code.
