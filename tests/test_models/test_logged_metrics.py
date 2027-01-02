"""Tests for metrics logged by models if decoder lengths differ within a batch."""

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import pytest
import torch
from torchmetrics import MeanAbsoluteError

from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.metrics import MAE, MASE, RMSE, SMAPE, MultiLoss
from pytorch_forecasting.models import RecurrentNetwork, TemporalFusionTransformer

TFT_KWARGS = dict(hidden_size=4, hidden_continuous_size=2, attention_head_size=1)


def _make_dataset(target="sales", min_prediction_length=1, **kwargs):
    n_timesteps = 12
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        dict(
            group=np.repeat(["a", "b"], n_timesteps),
            time_idx=np.tile(np.arange(n_timesteps), 2),
            # values are far from the padding value 0
            sales=rng.normal(loc=100.0, size=2 * n_timesteps),
            returns=rng.normal(loc=300.0, size=2 * n_timesteps),
            weight=rng.uniform(0.5, 1.5, size=2 * n_timesteps),
        )
    )
    return TimeSeriesDataSet(
        data,
        time_idx="time_idx",
        target=target,
        group_ids=["group"],
        max_encoder_length=4,
        min_prediction_length=min_prediction_length,
        max_prediction_length=4,
        time_varying_unknown_reals=[target] if isinstance(target, str) else target,
        **kwargs,
    )


def _make_dataloader(dataset):
    """Return dataloader with one batch."""
    return dataset.to_dataloader(train=False, batch_size=len(dataset), num_workers=0)


def _make_trainer():
    return pl.Trainer(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )


@pytest.mark.parametrize("min_prediction_length", [1, 4], ids=["padded", "equal"])
@pytest.mark.parametrize("target", ["sales", ["sales", "returns"]], ids=["one", "two"])
def test_logged_metrics_ignore_padded_values(target, min_prediction_length):
    """Logged metrics are averages over the time steps which exist in the data."""
    dataset = _make_dataset(target, min_prediction_length)
    dataloader = _make_dataloader(dataset)
    model = TemporalFusionTransformer.from_dataset(
        dataset,
        loss=MAE() if isinstance(target, str) else MultiLoss([MAE(), MAE()]),
        logging_metrics=[MAE(), RMSE(), MeanAbsoluteError()],
        **TFT_KWARGS,
    )
    logged = _make_trainer().validate(model, dataloader, verbose=False)[0]

    x, (y, _) = next(iter(dataloader))
    lengths = x["decoder_lengths"]
    assert (lengths.min() < lengths.max()) == (min_prediction_length == 1)
    model.eval()
    with torch.no_grad():
        prediction = model(x)["prediction"]
    if isinstance(target, str):
        y, prediction, prefixes = [y], [prediction], [""]
    else:
        prefixes = [f"{name} " for name in target]

    for y_true, y_pred, prefix in zip(y, prediction, prefixes, strict=True):
        errors = torch.cat(
            [
                y_pred[idx, :length, 0] - y_true[idx, :length]
                for idx, length in enumerate(lengths)
            ]
        )
        mae = errors.abs().mean().item()
        rmse = errors.pow(2).mean().sqrt().item()
        assert logged[f"{prefix}val_MAE"] == pytest.approx(mae, rel=1e-4)
        assert logged[f"{prefix}val_RMSE"] == pytest.approx(rmse, rel=1e-4)
        # metric of torchmetrics
        assert logged[f"{prefix}val_TorchMetricWrapper"] == pytest.approx(mae, rel=1e-4)


@pytest.mark.parametrize(
    "model_class, metric, weight",
    [
        (TemporalFusionTransformer, MAE, None),
        (TemporalFusionTransformer, RMSE, None),
        (TemporalFusionTransformer, SMAPE, None),
        (TemporalFusionTransformer, MASE, None),
        (TemporalFusionTransformer, MAE, "weight"),
        (RecurrentNetwork, MAE, None),
    ],
)
def test_logged_metric_equals_loss(model_class, metric, weight):
    """Metric has the same value no matter if it is used as loss or is logged."""
    dataset = _make_dataset(weight=weight)
    dataloader = _make_dataloader(dataset)
    kwargs = TFT_KWARGS if model_class is TemporalFusionTransformer else {}
    model = model_class.from_dataset(
        dataset, loss=metric(), logging_metrics=[metric()], **kwargs
    )
    trainer = _make_trainer()

    for stage, evaluate in [("val", trainer.validate), ("test", trainer.test)]:
        logged = evaluate(model, dataloader, verbose=False)[0]
        assert logged[f"{stage}_{metric.__name__}"] == pytest.approx(
            logged[f"{stage}_loss"], rel=1e-4
        )
