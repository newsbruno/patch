from dataclasses import dataclass

import torch
import torch.nn as nn

from patch.config import DistillationConfig, PatchConfig
from patch.encoder import PatchEncoder
from patch.training.distillation import DistillationStepResult, DistillationTrainer


@dataclass
class FakeModelOutput:
    logits: torch.Tensor
    hidden_states: tuple[torch.Tensor, ...] | None = None


class FakeLLM(nn.Module):
    def __init__(self, d_model: int, vocab_size: int = 100) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        **kwargs: object,
    ) -> FakeModelOutput:
        logits = self.proj(inputs_embeds)
        return FakeModelOutput(logits=logits)


class TestDistillationTrainer:
    def setup_method(self) -> None:
        torch.manual_seed(42)
        self.config = PatchConfig(
            d_model=32,
            num_patches=4,
            encoder_num_layers=1,
            encoder_num_heads=4,
            encoder_intermediate_size=64,
        )
        self.encoder = PatchEncoder(self.config)
        self.teacher = FakeLLM(32)
        self.student = FakeLLM(32)
        self.trainer = DistillationTrainer(
            encoder=self.encoder,
            teacher_model=self.teacher,
            student_model=self.student,
            config=DistillationConfig(hidden_weight=0.0),
        )

    def test_train_step_returns_result(self) -> None:
        full = torch.randn(1, 20, 32)
        verbatim = torch.randn(1, 8, 32)
        compressible = torch.randn(1, 12, 32)
        result = self.trainer.train_step(full, verbatim, compressible)
        assert isinstance(result, DistillationStepResult)
        assert result.loss >= 0

    def test_encoder_params_update(self) -> None:
        params_before = [p.clone() for p in self.encoder.parameters()]
        full = torch.randn(1, 20, 32)
        verbatim = torch.randn(1, 8, 32)
        compressible = torch.randn(1, 12, 32)
        self.trainer.train_step(full, verbatim, compressible)
        params_after = list(self.encoder.parameters())
        changed = any(
            not torch.equal(b, a) for b, a in zip(params_before, params_after)
        )
        assert changed

    def test_teacher_frozen(self) -> None:
        for p in self.teacher.parameters():
            assert not p.requires_grad

    def test_student_frozen(self) -> None:
        for p in self.student.parameters():
            assert not p.requires_grad

    def test_multiple_steps_reduce_loss(self) -> None:
        torch.manual_seed(42)
        full = torch.randn(2, 16, 32)
        verbatim = torch.randn(2, 6, 32)
        compressible = torch.randn(2, 10, 32)

        first_loss = self.trainer.train_step(full, verbatim, compressible).loss
        for _ in range(20):
            result = self.trainer.train_step(full, verbatim, compressible)
        assert result.loss < first_loss
