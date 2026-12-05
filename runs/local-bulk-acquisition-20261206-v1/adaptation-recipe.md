# A3 and A4 recipe for later approval

Use the sealed four leave-one-drive-out folds. Start each fit from the original checkpoint. Train on the other three drives only and hold the evaluation drive out of loading, tuning and case selection. Freeze all parameters and buffers except the prescribed weights or factors. Preserve the range proposals.

Both methods target the active deformable camera-fusion attention value and output projections and the second shared ROI-head 1×1 convolution. A3 trains their full matrices only, with expected 73,728 weights. A4 keeps those matrices frozen and adds rank-4 factors, alpha 4 and scale 1, with one factor in each pair initialized to zero and expected 3,072 trainable weights. Verify names, dimensions and counts against the loaded checkpoint before any future fit.

The original matched schedule is 256 optimizer updates, four frames via batch-one gradient accumulation per update, AdamW, constant learning rate 0.0001, zero weight decay, seed 2026 and FP32. Use equal expected weight for the three training drives and identical frame order and augmentations across methods. Start with identity augmentation and keep frozen normalization and stochastic layers in evaluation mode. Check independent fold initialization, zero-initial A4 parity, intended gradient flow, parameter changes and finite loss in a separately approved smoke stage.
