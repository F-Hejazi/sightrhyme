# SightRhyme

Attribute-conditioned visual similarity with frozen vision encoders.

SightRhyme asks whether a small frozen vision encoder (DINOv2 ViT-S/14) with lightweight
projection heads can learn human judgments of similarity *with respect to a chosen attribute*
(camera distance, lighting warmth, lighting direction, color saturation), using the
[TPIPS odd-one-out dataset](https://huggingface.co/datasets/sywang/tpips-odd-one-out).

> Status: in progress (course final project, COMS W 4995 Deep Learning for Computer Vision, Columbia, Fall 2026).
> Full run instructions will be added when the pipeline is complete.

## Repository layout

```
src/sightrhyme/   library code (data loading, features, models, metrics)
configs/          frozen experiment settings (attribute mapping, splits)
notebooks/        thin Colab drivers that import from src/
```

## Data

TPIPS is released under the Adobe Research License (noncommercial research and teaching).
Its images are **not** included in this repository; download them from Hugging Face.

## License

Code: MIT (see `LICENSE`). Data keeps its own license.
