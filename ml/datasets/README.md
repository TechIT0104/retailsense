# Datasets

| Dataset | Purpose | How to get |
|---|---|---|
| MSMT17 | Backbone pretraining | Paper: https://arxiv.org/abs/1711.08565 (search GitHub/Kaggle/Zenodo) |
| DeepChange | Cloth-changing fine-tuning | Paper: https://arxiv.org/abs/2105.14685 (search GitHub/Zenodo) |
| COCAS | Identity diversity | Paper: https://arxiv.org/pdf/2005.07862 (search GitHub/Zenodo) |
| PRCC | Cloth-changing evaluation benchmark | Paper: https://arxiv.org/abs/2005.14654 (search GitHub/Zenodo or contact authors) |
| Stanford Drone | Trajectory pretraining (optional) | https://cvgl.stanford.edu/projects/uav_data/ |

## Expected layout after download

```
ml/datasets/data/
├── prcc/
│   └── rgb/
│       ├── train/<person_id>/<A|B|C>_*.jpg   # A,B same clothes; C different
│       ├── val/...
│       └── test/...
└── market1501/
    ├── bounding_box_train/
    ├── bounding_box_test/
    └── query/
```

PRCC naming: per identity, camera A and B = same clothing, camera C =
different clothing. The cloth-changing evaluation protocol uses C as query
against A/B gallery.

## Note on the plan's Google Drive link
The PRCC link in the original plan is an unofficial mirror — prefer the
authors' form above; mirrors get taken down and may be modified.
