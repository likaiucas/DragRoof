# Validation scope

## ViT-B export

The local candidate is the 48th epoch of the original FM4Foot ViT-B run with BONAI initialization. The state dictionary has 334 entries including two legacy normalization buffers. The portable model has 94,523,952 parameters. Its loader checks the remaining keys strictly. The exported tensor file has SHA-256 `666b46d327238d61bacaac4c1e1de7c033c1e01dd848d93637cf3fd6d8a9340e`.

## Checks performed

- Compared a shared RGB tensor and three roof masks from one real test image against the original detector on a GPU. Using the same weights and identical inputs at each of five iterations, the largest absolute difference was zero for the image embedding, global vectors, residual vectors, mask logits and continuation probabilities. The two mask translation functions also agreed. This comparison used the historical trajectory and did not test the final fusion or independent image loaders.
- Ran standalone CPU inference from a Shanghai image and its 60 roof annotations. All 60 output IDs matched. The aEPE on this single image was 4.7083 pixels. No test images or reference labels are distributed.
- Ran one CPU optimization step on synthetic data with the full ViT-B checkpoint and frozen image encoder. Saved and reloaded the fine-tuned weights and produced three predictions. Also ran a small-model training step.
- Unit tests cover stopping, the last-step fallback, shift direction, ID checks, strict length groups, angular error, prompt batching, training gradients and checkpoint loading.

## Remaining checks before a benchmark release

The Pillow rasterizer, resizing and nearest-neighbor mask translation can differ from the original data pipeline. Current inference preserves IDs directly. Historical box-based output matching is not reproduced. Neither a complete benchmark replay nor a full retraining run has been performed. The single-image result is a smoke test.
