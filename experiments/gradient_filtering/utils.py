import torch
from typing import Callable, Iterable


class Recorder:
    def __init__(
        self,
        white_list: Iterable[str] | None = None,
        black_list: Iterable[str] | None = None,
        filter_: Callable[[str], bool] | None = None,
    ) -> None:
        self.entry = {}
        self.history = []
        self.signature: list | None = None
        self.step_signature = []
        self.white_list = set(white_list) if white_list else set()
        self.black_list = set(black_list) if black_list else set()
        self.filter_ = filter_

    def is_measuring(self, name: str) -> bool:
        if self.white_list and name not in self.white_list:
            return False
        if self.black_list and name in self.black_list:
            return False
        return not self.filter_ or self.filter_(name)

    def record(self, name: str, value: torch.Tensor):
        if not self.is_measuring(name):
            return
        self.entry.setdefault(name, []).append(value.to(dtype=torch.float16))
        self.step_signature.append((name, value.shape))

    def step(self):
        if self.signature is None:
            self.signature = self.step_signature
        else:
            assert self.signature == self.step_signature, f"Signature mismatch: prev={self.signature} vs cur={self.step_signature}"
        self.step_signature = []
        self.history.append(self.entry)
        self.entry = {}

    class Measure:
        def __init__(self, recorder: Recorder, name: str) -> None:
            self.recorder = recorder
            self.name = name

        def set(self, value: torch.Tensor):
            self.recorder.record(self.name, value)

    def measures(self, name: str) -> Measure | None:
        if self.is_measuring(name):
            return self.Measure(self, name)
        return None
