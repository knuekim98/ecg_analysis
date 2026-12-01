# Third-party ST-MEM encoder

Source: [VUNO ST-MEM](https://github.com/vuno/ST-MEM), commit `311c6446894dee4126db8d2520024e9f62cf1616`.
Authors: Yeongyeon Na, Minje Park, Yunwon Tae, Sunghoon Joo. Original ViT components acknowledge lucidrains in their source headers.

`vit.py` is unchanged. In `st_mem_vit.py`, only `from models.encoder.vit import TransformerBlock` was changed to the relative import `from .vit import TransformerBlock` for this package. Original copyright notices are retained. This directory is under **CC BY-NC 4.0**, reproduced in [LICENSE](LICENSE); it is not relicensed under any surrounding project terms. No endorsement by the authors is implied. Cite [Na et al., ICLR2024](https://openreview.net/forum?id=WcOohbsF4H) when reporting use.

The public pretrained encoder is downloaded separately from the authors' README link. It is not included in Git. This project's probe and preprocessing are described in the parent README, including differences from the paper's evaluation.
