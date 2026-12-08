"""Bounded TabM training with chronological early stopping."""
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from cri.modelling import make_pipeline
from cri.survival_study import EXTRA_FEATURES, INPUTS


@dataclass(frozen=True)
class TabMConfig:
    architecture: str
    width: int
    learning_rate: float
    members: int = 8
    epochs: int = 20
    patience: int = 4
    batch_size: int = 512


CONFIGURATIONS = (TabMConfig("tabm-mini", 64, .002), TabMConfig("tabm", 96, .001))


class TabMClassifier:
    """Averaged member probabilities from an official TabM backbone."""

    def __init__(self, config: TabMConfig) -> None:
        self.config = config

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame):
        import torch
        from tabm import TabM

        cfg = self.config
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.preprocessing: Pipeline = make_pipeline(None, EXTRA_FEATURES)["preprocessing"]
        x = torch.as_tensor(self.preprocessing.fit_transform(train[INPUTS]), dtype=torch.float32)
        y = torch.as_tensor(train.churn.to_numpy(), dtype=torch.long)
        v = torch.as_tensor(self.preprocessing.transform(validation[INPUTS]), dtype=torch.float32)
        self.model = TabM.make(
            n_num_features=x.shape[1], d_out=2, arch_type=cfg.architecture,
            n_blocks=2, d_block=cfg.width, k=cfg.members,
        )
        self.parameters = sum(parameter.numel() for parameter in self.model.parameters())
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.learning_rate)
        loss_fn = torch.nn.CrossEntropyLoss()
        self.history = []
        best_score = -np.inf
        for epoch in range(1, cfg.epochs + 1):
            self.model.train()
            for indices in torch.randperm(len(x)).split(cfg.batch_size):
                optimizer.zero_grad()
                logits = self.model(x[indices]).flatten(0, 1)
                loss = loss_fn(logits, y[indices].repeat_interleave(cfg.members))
                loss.backward()
                optimizer.step()
            score = float(average_precision_score(validation.churn, self._scores(v)))
            self.history.append(score)
            if score > best_score:
                best_score = score
                self.best_epoch = epoch
                best_model = deepcopy(self.model.state_dict())
            if epoch - self.best_epoch >= cfg.patience:
                break
        self.model.load_state_dict(best_model)
        return self

    def _scores(self, values) -> np.ndarray:
        import torch

        self.model.eval()
        with torch.inference_mode():
            return np.concatenate([
                self.model(batch).softmax(dim=-1)[:, :, 1].mean(dim=1).numpy()
                for batch in values.split(self.config.batch_size)
            ])

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        import torch

        values = self.preprocessing.transform(frame[INPUTS])
        return self._scores(torch.as_tensor(values, dtype=torch.float32))
