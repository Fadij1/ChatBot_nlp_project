"""Tests for chatbot.training.hf_utils on a tiny randomly initialised BERT.

Course topic: NLP with Deep Learning — fine-tuning Transformers.
No download: the model is built from a small ``BertConfig``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset
from transformers import BertConfig, BertForSequenceClassification, BertForTokenClassification, TrainingArguments

from chatbot.training import hf_utils
from chatbot.training.hf_utils import (
    WeightedLossTrainer,
    class_weights_sqrt_inv,
    compute_metrics_classification,
    compute_metrics_tokens,
    make_early_stopping,
    make_training_args,
    train_with_oom_retry,
)

CPU_HW = {"device": "cpu", "precision": "bf16", "allow_tf32": True, "dataloader_num_workers": 0}
MODEL_CFG = {"batch_size": 8, "grad_accum": 1, "lr_grid": [3e-4], "epochs": 1, "patience": 2,
             "warmup_ratio": 0.1, "weight_decay": 0.01, "label_smoothing": 0.1}


def tiny_config(num_labels: int) -> BertConfig:
    return BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                      intermediate_size=32, max_position_embeddings=32, num_labels=num_labels)


class ToyDataset(Dataset):
    def __init__(self, n: int = 32, seq: int = 6, token_labels: bool = False) -> None:
        g = torch.Generator().manual_seed(0)
        self.ids = torch.randint(5, 50, (n, seq), generator=g)
        self.y = (self.ids[:, 0] > 27).long()
        self.token_labels = token_labels

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> dict:
        item = {"input_ids": self.ids[i], "attention_mask": torch.ones_like(self.ids[i])}
        if self.token_labels:
            labels = (self.ids[i] > 27).long()
            labels[0] = -100
            item["labels"] = labels
        else:
            item["labels"] = self.y[i]
        return item


def test_eval_strategy_key_matches_installed_version() -> None:
    import inspect

    params = inspect.signature(TrainingArguments.__init__).parameters
    assert hf_utils.eval_strategy_key() in params


def test_make_training_args_cpu(tmp_path) -> None:
    args = make_training_args("tiny", MODEL_CFG, CPU_HW, output_dir=tmp_path / "runs")
    assert args.per_device_train_batch_size == 8
    assert args.per_device_eval_batch_size == 16
    assert args.learning_rate == pytest.approx(3e-4)
    assert args.bf16 is False and args.fp16 is False  # CPU -> fp32
    assert args.load_best_model_at_end and args.save_total_limit == 2
    assert args.label_smoothing_factor == pytest.approx(0.1)
    assert args.metric_for_best_model == "macro_f1"
    strategy = getattr(args, hf_utils.eval_strategy_key())
    assert str(getattr(strategy, "value", strategy)) == "epoch"


def test_make_training_args_token_task_has_no_label_smoothing(tmp_path) -> None:
    args = make_training_args("tiny", MODEL_CFG, CPU_HW, output_dir=tmp_path, classification=False,
                              metric_for_best_model="entity_f1", lr=1e-5)
    assert args.label_smoothing_factor == 0.0
    assert args.learning_rate == pytest.approx(1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_make_training_args_gpu_bf16(tmp_path) -> None:
    hw_cfg = dict(CPU_HW, device="cuda")
    args = make_training_args("tiny", MODEL_CFG, hw_cfg, output_dir=tmp_path)
    assert args.bf16 is True and args.fp16 is False


def test_early_stopping_patience() -> None:
    assert make_early_stopping({"patience": 3}).early_stopping_patience == 3


def test_compute_metrics_classification() -> None:
    logits = np.array([[2.0, 0.1], [0.1, 2.0], [2.0, 0.1], [0.3, 0.1]])
    labels = np.array([0, 1, 1, 0])
    m = compute_metrics_classification((logits, labels))
    assert m["accuracy"] == pytest.approx(0.75)
    assert 0 < m["macro_f1"] <= 1


def test_compute_metrics_tokens_skips_ignored() -> None:
    id2label = {0: "O", 1: "B-email", 2: "I-email"}
    labels = np.array([[-100, 1, 2, 0, -100]])
    logits = np.zeros((1, 5, 3))
    for t, cls in enumerate([0, 1, 2, 0, 1]):  # last position is ignored
        logits[0, t, cls] = 5.0
    m = compute_metrics_tokens((logits, labels), id2label)
    assert m["entity_f1"] == pytest.approx(1.0)
    assert m["token_accuracy"] == pytest.approx(1.0)


def test_class_weights_sqrt_inverse() -> None:
    w = class_weights_sqrt_inv([0, 0, 0, 0, 1, -100], num_classes=3)
    assert w.shape == (3,)
    assert w[1] / w[0] == pytest.approx(2.0)  # sqrt(4/1)
    assert w[2] == pytest.approx(w.max())  # unseen class gets the max weight


def _trainer_factory(tmp_path, model_cls=BertForSequenceClassification, token=False):
    def build(args: TrainingArguments) -> WeightedLossTrainer:
        torch.manual_seed(0)
        model = model_cls(tiny_config(2))
        return WeightedLossTrainer(
            model=model, args=args,
            train_dataset=ToyDataset(token_labels=token), eval_dataset=ToyDataset(16, token_labels=token),
            compute_metrics=(hf_utils.make_compute_metrics_tokens({0: "O", 1: "B-x"}) if token
                             else compute_metrics_classification),
            class_weights=torch.tensor([1.0, 2.0]),
        )
    return build


def test_weighted_loss_trainer_trains_classification(tmp_path) -> None:
    args = make_training_args("tiny", MODEL_CFG, CPU_HW, output_dir=tmp_path / "runs")
    trainer, out = train_with_oom_retry(_trainer_factory(tmp_path), args)
    assert np.isfinite(out.training_loss)
    metrics = trainer.evaluate()
    assert "eval_macro_f1" in metrics


def test_weighted_loss_trainer_token_classification(tmp_path) -> None:
    args = make_training_args("tiny_tok", MODEL_CFG, CPU_HW, output_dir=tmp_path / "runs",
                              classification=False, metric_for_best_model="entity_f1")
    trainer, out = train_with_oom_retry(_trainer_factory(tmp_path, BertForTokenClassification, token=True), args)
    assert np.isfinite(out.training_loss)
    assert "eval_entity_f1" in trainer.evaluate()


def test_weighted_loss_matches_manual_cross_entropy(tmp_path) -> None:
    args = make_training_args("tiny", MODEL_CFG, CPU_HW, output_dir=tmp_path / "runs")
    trainer = _trainer_factory(tmp_path)(args)
    trainer.model.eval()  # no dropout, so both forward passes match
    batch = {k: torch.stack([ToyDataset()[i][k] for i in range(4)]) for k in ("input_ids", "attention_mask", "labels")}
    loss = trainer.compute_loss(trainer.model, dict(batch))
    with torch.no_grad():
        logits = trainer.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    expected = torch.nn.functional.cross_entropy(logits, batch["labels"], weight=torch.tensor([1.0, 2.0]),
                                                 label_smoothing=0.1)
    assert float(loss.detach()) == pytest.approx(float(expected), rel=1e-4)


def test_oom_retry_halves_batch(tmp_path) -> None:
    seen: list[tuple[int, int, bool]] = []

    class FakeTrainer:
        def __init__(self, args):
            self.args = args

        def train(self):
            a = self.args
            seen.append((a.per_device_train_batch_size, a.gradient_accumulation_steps,
                         hf_utils.checkpointing_enabled(a)))
            if a.per_device_train_batch_size > 2:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return "ok"

    args = make_training_args("tiny", MODEL_CFG, CPU_HW, output_dir=tmp_path)  # batch 8
    trainer, out = train_with_oom_retry(FakeTrainer, args, max_retries=2)
    assert out == "ok"
    assert seen == [(8, 1, False), (4, 2, True), (2, 4, True)]


def test_oom_retry_gives_up(tmp_path) -> None:
    class AlwaysOOM:
        def __init__(self, args):
            self.args = args

        def train(self):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    args = make_training_args("tiny", MODEL_CFG, CPU_HW, output_dir=tmp_path)
    with pytest.raises(RuntimeError, match="after 2 retries"):
        train_with_oom_retry(AlwaysOOM, args, max_retries=2)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_weighted_loss_trainer_on_cuda_bf16(tmp_path) -> None:
    hw_cfg = dict(CPU_HW, device="cuda")
    args = make_training_args("tiny", MODEL_CFG, hw_cfg, output_dir=tmp_path / "runs")
    trainer, out = train_with_oom_retry(_trainer_factory(tmp_path), args)
    assert args.bf16 and np.isfinite(out.training_loss)
    assert next(trainer.model.parameters()).device.type == "cuda"
