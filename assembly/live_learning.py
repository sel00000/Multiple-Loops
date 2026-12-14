"""One writer for the live replay table and the model. Actors see only completed snapshots."""

import threading
import time
from dataclasses import dataclass

import torch

from .live_model import LiveModel

BLOCK = 5
LR = 3e-4


@dataclass(frozen=True)
class Snapshot:
    updates: int
    rows: int
    loss: float
    published: float
    weights: dict


class Learner:
    def __init__(self, seed, autonorm, batch, device):
        if min(autonorm, batch) < 1:
            raise ValueError("autonorm and batch must be positive")
        self.device, self.batch, self.autonorm = device, batch, autonorm
        torch.manual_seed(seed)
        self.model = LiveModel().to(device)
        self.cv = threading.Condition()
        self.pending = []
        self.closing = False
        self.snapshot = self.error = None
        self.worker = threading.Thread(target=self._run, name="live-learner")

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, exc_type, *_):
        with self.cv:
            self.closing = True
            self.cv.notify_all()
        self.worker.join()
        if exc_type is None:
            self.latest()

    def add(self, rows):
        with self.cv:
            if self.closing:
                raise RuntimeError("learner already closed")
            self.pending.append(rows)
            self.cv.notify_all()

    def latest(self):
        with self.cv:
            if self.error:
                raise RuntimeError("live learner failed") from self.error
            return self.snapshot

    def _run(self):
        try:
            self._train()
        except Exception as exc:  # noqa: BLE001 - propagate worker failures to the controlling thread.
            with self.cv:
                self.error = exc
                self.cv.notify_all()

    def _train(self):
        model = self.model
        # AdamW with zero weight decay on the encoder is Adam.
        optim = torch.optim.AdamW(
            [
                {"params": model.encoder.parameters(), "weight_decay": 0.0},
                {
                    "params": [
                        p for k, p in model.named_parameters() if not k.startswith("encoder.")
                    ]
                },
            ],
            lr=LR,
            weight_decay=1e-4,
        )
        stats, data, updates = [], None, 0
        while True:
            with self.cv:
                if len(stats) < self.autonorm:
                    self.cv.wait_for(lambda: self.pending or self.closing)
                if self.closing and not self.pending:
                    return
                new, self.pending = self.pending, []
            for episode in new:
                if len(stats) < self.autonorm and len(episode[0]) >= 10:
                    stats.append(episode)
                    if len(stats) == self.autonorm:
                        model.fit(stats)
                batch = tuple(x.to(self.device) for x in episode)
                data = (
                    batch if data is None else tuple(torch.cat(pair) for pair in zip(data, batch))
                )
            if len(stats) < self.autonorm:
                continue
            losses = []
            n = len(data[0])
            for _ in range(BLOCK):
                index = torch.randint(n, (self.batch,), device=self.device)
                loss = model.loss(*(x[index] for x in data))
                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
                optim.step()
                losses.append(loss.detach())
                updates += 1
            # copy=True is essential when training on CPU. Never share mutable parameter storage.
            weights = {k: v.to("cpu", copy=True) for k, v in model.state_dict().items()}
            mean = torch.stack(losses).mean().item()
            if not torch.isfinite(torch.tensor(mean)) or not all(
                v.isfinite().all() for v in weights.values()
            ):
                raise FloatingPointError("non-finite policy update")
            with self.cv:
                self.snapshot = Snapshot(updates, n, mean, time.monotonic(), weights)
                self.cv.notify_all()
