# noinspection PyTypeChecker
from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.textcnn.io_utils import write_json

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_train_config(project_root: Optional[Path] = None) -> Dict[str, Any]:
    root = project_root or _project_root()
    config_path = root / "config" / "textcnn_train_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"未找到TextCNN训练配置文件：{config_path}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def _load_torch() -> Tuple[Any, Any, Any, Any]:
    return torch, nn, DataLoader, TensorDataset


def _read_training_examples(train_txt: Path) -> List[Tuple[str, str]]:
    examples: List[Tuple[str, str]] = []
    for raw_line in train_txt.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or "\t" not in line:
            continue
        text, label = line.split("\t", 1)
        text = text.strip()
        label = label.strip()
        if not text or not label:
            continue
        examples.append((text, label))
    return examples


def _build_label_mapping(labels: Sequence[str]) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    for label in labels:
        if label not in mapping:
            mapping[label] = len(mapping)
    return mapping


def _build_vocab(texts: Sequence[str], max_vocab_size: int, min_freq: int) -> Dict[str, int]:
    counter: Counter = Counter()
    for text in texts:
        counter.update(token for token in text.split() if token)

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    sorted_tokens = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    for token, count in sorted_tokens:
        if count < min_freq:
            continue
        if max_vocab_size > 0 and len(vocab) >= max_vocab_size:
            break
        if token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def _encode_text(text: str, vocab: Dict[str, int], max_len: int) -> List[int]:
    tokens = [token for token in text.split() if token]
    if max_len <= 0:
        max_len = max(1, len(tokens))
    token_ids = [vocab.get(token, vocab[UNK_TOKEN]) for token in tokens[:max_len]]
    if len(token_ids) < max_len:
        token_ids.extend([vocab[PAD_TOKEN]] * (max_len - len(token_ids)))
    return token_ids


def _split_indices(size: int, validation_fraction: float, min_validation_rows: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if size < 2 or validation_fraction <= 0 or size < min_validation_rows:
        indices = np.arange(size)
        return indices, np.array([], dtype=np.int64)

    valid_count = max(1, int(size * validation_fraction))
    valid_count = min(valid_count, size - 1)
    rng = np.random.default_rng(seed)
    indices = np.arange(size)
    rng.shuffle(indices)
    valid_indices = indices[:valid_count]
    train_indices = indices[valid_count:]
    if train_indices.size == 0:
        train_indices = indices
        valid_indices = np.array([], dtype=np.int64)
    return train_indices, valid_indices


class TextCNNModule(nn.Module):
    def __init__(
        self,
        nn_module,
        vocab_size: int,
        embedding_dim: int,
        num_classes: int,
        kernel_sizes: Sequence[int],
        num_filters: int,
        dropout: float,
        pad_idx: int,
    ):
        super().__init__()
        self.embedding = nn_module.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.convs = nn_module.ModuleList(
            [nn_module.Conv1d(in_channels=embedding_dim, out_channels=num_filters, kernel_size=kernel_size) for kernel_size in kernel_sizes]
        )
        self.dropout = nn_module.Dropout(dropout)
        self.fc = nn_module.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        from torch import cat

        embedded = self.embedding(x).transpose(1, 2)
        pooled_outputs = []
        for conv in self.convs:
            conv_out = conv(embedded)
            pooled_outputs.append(conv_out.relu().max(dim=2).values)
        features = self.dropout(cat(pooled_outputs, dim=1))
        return self.fc(features)



def _run_epoch(model, dataloader, criterion, optimizer, device, torch, grad_clip: float) -> Tuple[float, float]:
    from torch.nn.utils import clip_grad_norm_

    model.train()
    total_loss = 0.0
    total_correct = 0
    total_rows = 0

    for batch_x, batch_y in dataloader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        if grad_clip > 0:
            clip_grad_norm_(list(model.parameters()), grad_clip)
        optimizer.step()

        batch_size = int(batch_y.size(0))
        total_loss += float(loss.item()) * batch_size
        total_correct += int((logits.argmax(dim=1) == batch_y).sum().item())
        total_rows += batch_size

    if total_rows == 0:
        return 0.0, 0.0
    return total_loss / total_rows, total_correct / total_rows


def _evaluate(model, dataloader, criterion, device, torch) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_rows = 0

    with torch.no_grad():
        for batch_x, batch_y in dataloader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)

            batch_size = int(batch_y.size(0))
            total_loss += float(loss.item()) * batch_size
            total_correct += int((logits.argmax(dim=1) == batch_y).sum().item())
            total_rows += batch_size

    if total_rows == 0:
        return 0.0, 0.0
    return total_loss / total_rows, total_correct / total_rows


def train_textcnn(input_txt: Any, model_out_prefix: Any, project_root: Optional[Path] = None) -> Dict[str, str]:
    root = project_root or _project_root()
    train_cfg = _load_train_config(root)
    torch, nn, DataLoader, TensorDataset = _load_torch()

    train_txt = Path(input_txt)
    model_out_prefix = Path(model_out_prefix)
    model_out_prefix.parent.mkdir(parents=True, exist_ok=True)

    examples = _read_training_examples(train_txt)
    if not examples:
        raise ValueError("训练文本为空或格式不正确，至少需要一行 '<特征字符串>\t<标签>'。")

    texts = [text for text, _ in examples]
    labels = [label for _, label in examples]
    label_to_id = _build_label_mapping(labels)
    if len(label_to_id) < 2:
        raise ValueError("TextCNN分类至少需要2个标签。")

    max_vocab_size = int(train_cfg.get("max_vocab_size", 50000))
    min_freq = int(train_cfg.get("min_freq", 1))
    vocab = _build_vocab(texts, max_vocab_size=max_vocab_size, min_freq=min_freq)

    kernel_sizes = tuple(int(item) for item in train_cfg.get("kernel_sizes", [2, 3, 4]))
    configured_max_len = int(train_cfg.get("max_seq_len", 32))
    observed_max_len = max(len(text.split()) for text in texts)
    if configured_max_len > 0:
        max_len = max(1, min(configured_max_len, observed_max_len))
    else:
        max_len = max(1, observed_max_len)
    max_len = max(max_len, max(kernel_sizes))

    sequences = [_encode_text(text, vocab, max_len) for text in texts]
    label_ids = [label_to_id[label] for label in labels]

    validation_fraction = float(train_cfg.get("validation_fraction", 0.1))
    min_validation_rows = int(train_cfg.get("min_validation_rows", 100))
    seed = int(train_cfg.get("seed", 2026))
    train_indices, valid_indices = _split_indices(len(sequences), validation_fraction, min_validation_rows, seed)

    train_features = np.asarray([sequences[i] for i in train_indices], dtype=np.int64)
    train_targets = np.asarray([label_ids[i] for i in train_indices], dtype=np.int64)
    valid_features = np.asarray([sequences[i] for i in valid_indices], dtype=np.int64)
    valid_targets = np.asarray([label_ids[i] for i in valid_indices], dtype=np.int64)

    batch_size = int(train_cfg.get("batch_size", 32))
    epochs = int(train_cfg.get("epochs", 20))
    learning_rate = float(train_cfg.get("learning_rate", 0.001))
    embedding_dim = int(train_cfg.get("embedding_dim", 128))
    num_filters = int(train_cfg.get("num_filters", 128))
    dropout = float(train_cfg.get("dropout", 0.5))
    patience = int(train_cfg.get("patience", 5))
    grad_clip = float(train_cfg.get("grad_clip", 0.0))

    device_name = str(train_cfg.get("device", "auto")).lower()
    if device_name == "cpu":
        device = torch.device("cpu")
    elif device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("配置要求使用CUDA，但当前环境不可用。")
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TextCNNModule(
        nn_module=nn,
        vocab_size=len(vocab),
        embedding_dim=embedding_dim,
        num_classes=len(label_to_id),
        kernel_sizes=kernel_sizes,
        num_filters=num_filters,
        dropout=dropout,
        pad_idx=vocab[PAD_TOKEN],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(list(model.parameters()), lr=learning_rate)

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(train_features, dtype=torch.long),
            torch.tensor(train_targets, dtype=torch.long),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    valid_loader = None
    if len(valid_features) > 0 and len(valid_targets) > 0:
        valid_loader = DataLoader(
            TensorDataset(
                torch.tensor(valid_features, dtype=torch.long),
                torch.tensor(valid_targets, dtype=torch.long),
            ),
            batch_size=batch_size,
            shuffle=False,
        )

    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_valid_loss = float("inf")
    best_valid_acc = 0.0
    history: List[Dict[str, Any]] = []
    stale_rounds = 0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = _run_epoch(model, train_loader, criterion, optimizer, device, torch, grad_clip)
        if valid_loader is not None:
            valid_loss, valid_acc = _evaluate(model, valid_loader, criterion, device, torch)
            monitor_loss = valid_loss
        else:
            valid_loss, valid_acc = train_loss, train_acc
            monitor_loss = train_loss

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(train_loss),
                "train_acc": float(train_acc),
                "valid_loss": float(valid_loss),
                "valid_acc": float(valid_acc),
            }
        )

        if monitor_loss < best_valid_loss:
            best_valid_loss = float(monitor_loss)
            best_valid_acc = float(valid_acc)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_rounds = 0
        else:
            stale_rounds += 1
            # Early stopping: stop when stale_rounds reaches patience.
            # Use monitored loss (validation loss if available; otherwise training loss).
            if patience > 0 and stale_rounds >= patience:
                break

    model.load_state_dict(best_state)

    model_path = model_out_prefix.with_suffix(".pt")
    checkpoint = {
        "state_dict": best_state,
        "vocab": vocab,
        "label_to_id": label_to_id,
        "id_to_label": {str(idx): label for label, idx in label_to_id.items()},
        "max_len": int(max_len),
        "embedding_dim": int(embedding_dim),
        "num_filters": int(num_filters),
        "kernel_sizes": [int(item) for item in kernel_sizes],
        "dropout": float(dropout),
        "pad_idx": int(vocab[PAD_TOKEN]),
        "unk_idx": int(vocab[UNK_TOKEN]),
        "metrics": {
            "best_epoch": int(best_epoch),
            "best_valid_loss": float(best_valid_loss),
            "best_valid_acc": float(best_valid_acc),
        },
        "train_config": train_cfg,
    }
    torch.save(checkpoint, model_path)

    log_path = root / "logs" / f"{model_out_prefix.name}.txt"
    log_payload = {
        "input_txt": str(train_txt),
        "output_model": str(model_path),
        "rows": int(len(examples)),
        "train_rows": int(len(train_features)),
        "valid_rows": int(len(valid_features)),
        "vocab_size": int(len(vocab)),
        "label_size": int(len(label_to_id)),
        "max_len": int(max_len),
        "device": str(device),
        "history": history,
        "metrics": checkpoint["metrics"],
        "label_to_id": label_to_id,
    }
    write_json(log_path, log_payload)

    return {
        "model_path": str(model_path),
        "log_path": str(log_path),
        "train_rows": str(len(train_features)),
        "valid_rows": str(len(valid_features)),
        "vocab_size": str(len(vocab)),
        "label_size": str(len(label_to_id)),
        "best_epoch": str(best_epoch),
        "best_valid_acc": f"{best_valid_acc:.4f}",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="processed training txt path")
    parser.add_argument("--output", required=True, help="model output prefix, without extension")
    args = parser.parse_args()

    result = train_textcnn(args.input, args.output)
    print(f"saved model to {result['model_path']}")


if __name__ == "__main__":
    main()

