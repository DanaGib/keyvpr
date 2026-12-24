# SuperPoint-guided SALAD

Dense SALAD remains S0. S1-S4 freeze the S0 DINOv2 backbone, copy the S0 SALAD head, and train a projection plus that copied head. Retrieval is still one L2-normalized 8448-D descriptor and one full-database FAISS search.

## Experiments

- S1: dense patch tokens, identity 768-to-768 projection, retrained copied head.
- S2: uniform locations matched to SuperPoint counts, local channels zeroed.
- S3: SuperPoint locations, context only, local channels zeroed.
- S4: SuperPoint locations plus independently L2-normalized SuperPoint descriptors.

S2-S4 concatenate 768-D context with 256-D local channels, then project 1024-D rows to 768-D. SuperPoint stays frozen. ImageNet tensors are denormalized once before SuperPoint. Keypoints stay integer pixel indices. DINOv2 is sampled at pixel centers with `align_corners=False` and border padding.

If an image has 64 or fewer valid tokens, unused patch-center context with zero local channels is appended until 65 tokens. Masked Sinkhorn then uses the valid count. Softmax fallback is not used.

## Train and evaluate

```bash
python main.py --config configs/s4_superpoint_salad.yaml wandb.run_name=s4_local
python eval_all.py --models salad --ckpt logs/checkpoints/<run>/last.ckpt --datasets pitts30k_val pitts30k_test MSLS --cache_dir results/desc_cache_<run>
```

Use a dedicated `--cache_dir` per checkpoint. The uncommitted `salad_superpoint` path is a failed naive control, not S4.
