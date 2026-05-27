# Dataset Usage

All shared datasets are prepared under `/data`. The manifest at
`/data/MANIFEST.json` records the exact paths and can be treated as the source
of truth.

To recreate or repair the dataset tree, run this from `/workspace`:

```bash
uv run python scripts/prepare_datasets.py
```

The preparation script is idempotent. It skips datasets that are already
materialized.

## Quick Reference

| Dataset | Path | Format | Splits |
| --- | --- | --- | --- |
| MNIST | `/data/vision/mnist` | Hugging Face `DatasetDict` | `train`, `test` |
| Fashion-MNIST | `/data/vision/fashion_mnist` | Hugging Face `DatasetDict` | `train`, `test` |
| CIFAR-10 | `/data/vision/cifar10` | Hugging Face `DatasetDict` | `train`, `test` |
| CIFAR-100 | `/data/vision/cifar100` | Hugging Face `DatasetDict` | `train`, `test` |
| Oxford Flowers 102 | `/data/vision/oxford_flowers102` | Hugging Face `DatasetDict` | `train`, `validation`, `test` |
| SST-2 | `/data/text/sst2` | Hugging Face `DatasetDict` | `train`, `validation`, `test` |
| TREC-6 | `/data/text/trec6` | Hugging Face `DatasetDict` | `train`, `validation`, `test` |
| AG-News | `/data/text/ag_news` | Hugging Face `DatasetDict` | `train`, `test` |
| Penn Treebank | `/data/text/penn_treebank` | Plain text files | `train`, `valid`, `test` |
| ETT | `/data/timeseries/ett` | CSV files | `ETTh1`, `ETTh2`, `ETTm1`, `ETTm2` |
| Iris | `/data/tabular/iris` | CSV plus metadata | one CSV |

## Hugging Face Datasets

Most datasets are stored with `datasets.save_to_disk` and should be loaded
offline with `load_from_disk`:

```python
from datasets import load_from_disk

mnist = load_from_disk("/data/vision/mnist")
sst2 = load_from_disk("/data/text/sst2")

print(mnist["train"][0])
print(sst2["train"][0])
```

Do not call `load_dataset(..., download=True)` in experiments unless you
intentionally want to fetch a fresh upstream copy. Use the local `/data` paths
for reproducibility and to avoid wasting network and disk.

## Vision Datasets

Vision datasets expose PIL image columns. Column names differ by source:

| Dataset | Image column | Label column |
| --- | --- | --- |
| MNIST | `image` | `label` |
| Fashion-MNIST | `image` | `label` |
| CIFAR-10 | `img` | `label` |
| CIFAR-100 | `img` | `fine_label`; `coarse_label` is also available |
| Oxford Flowers 102 | `image` | `label` |

Example PyTorch wrapper:

```python
from datasets import load_from_disk
from torch.utils.data import DataLoader
from torchvision import transforms

ds = load_from_disk("/data/vision/cifar10")
to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

def transform(batch):
    return {
        "pixel_values": [to_tensor(image.convert("RGB")) for image in batch["img"]],
        "label": batch["label"],
    }

train = ds["train"].with_transform(transform)
loader = DataLoader(train, batch_size=128, shuffle=True)

batch = next(iter(loader))
images = batch["pixel_values"]
labels = batch["label"]
```

For MNIST or Fashion-MNIST, use `batch["image"]` and convert grayscale images
with `image.convert("L")` or `image.convert("RGB")` depending on the model.

## Text Datasets

SST-2, TREC-6, and AG-News are Hugging Face datasets:

```python
from datasets import load_from_disk

sst2 = load_from_disk("/data/text/sst2")
trec6 = load_from_disk("/data/text/trec6")
ag_news = load_from_disk("/data/text/ag_news")

sst2_text = sst2["train"][0]["sentence"]
trec_text = trec6["train"][0]["text"]
ag_text = ag_news["train"][0]["text"]
```

Text and label columns:

| Dataset | Text column | Label column |
| --- | --- | --- |
| SST-2 | `sentence` | `label` |
| TREC-6 | `text` | `label` |
| AG-News | `text` | `label` |

Penn Treebank is stored as standard language-modeling text files:

```python
from pathlib import Path

ptb_root = Path("/data/text/penn_treebank")
train_text = (ptb_root / "ptb.train.txt").read_text()
valid_text = (ptb_root / "ptb.valid.txt").read_text()
test_text = (ptb_root / "ptb.test.txt").read_text()
```

## Time Series

ETT is stored as the canonical ETT-small CSV files:

```python
import pandas as pd

ett_root = "/data/timeseries/ett"
etth1 = pd.read_csv(f"{ett_root}/ETTh1.csv")
etth2 = pd.read_csv(f"{ett_root}/ETTh2.csv")
ettm1 = pd.read_csv(f"{ett_root}/ETTm1.csv")
ettm2 = pd.read_csv(f"{ett_root}/ETTm2.csv")
```

The timestamp column is `date`; target and covariate columns follow the
standard ETT naming used in time-series forecasting papers.

## Tabular

Iris is stored as a CSV plus metadata:

```python
import json
from pathlib import Path

import pandas as pd

iris_root = Path("/data/tabular/iris")
iris = pd.read_csv(iris_root / "iris.csv")
metadata = json.loads((iris_root / "metadata.json").read_text())
```

The target column is `target`. Human-readable class names are in
`metadata["target_names"]`.
