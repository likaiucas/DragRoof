# Component provenance

The starting point is the authors' local FMFoot implementation of DragRoof. The upstream tree included the MIT text with a Li Kai copyright notice and a separate Apache 2.0 text. The existing repository license is retained in LICENSE. The MIT notice from FMFoot is preserved in LICENSE-MIT.

The image encoder, prompt encoder, two-way transformer and common layers are adapted from the Segment Anything components in FMFoot. Copyright (c) Meta Platforms, Inc. and affiliates. Their notices are retained. Changes remove registry and framework dependencies and unused experiment branches. The decoder uses the SAM upsampling and token design with the DragRoof prediction heads.

The code license does not grant rights to the ObliCity imagery, annotations or model checkpoints. See the dataset record for data terms.

The mmdet directory contains the authors' FMFoot fork of OpenMMLab MMDetection 2.3.0 (Apache License 2.0, https://github.com/open-mmlab/mmdetection). It includes project-specific detectors, heads, data pipelines and losses. The mmcv_custom extensions accompany that fork. The release adapts configuration paths and training entry points and provides a new polygon-prompt inference CLI. The framework removal described above applies only to the standalone dragroof package.
