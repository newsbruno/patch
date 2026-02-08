from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch.nn import functional
from torch.utils.data import DataLoader

from patch.config import DistillationConfig
from patch.encoder.base import BaseEncoder


@dataclass
class DistillationStepResult:
    loss: float
    logit_loss: float
    hidden_loss: float


class DistillationTrainer:
    """Trains a PatchEncoder via distillation from a frozen teacher LLM.

    The teacher runs on the full (uncompressed) prompt.
    The student runs on the patched (compressed) prompt.
    Only the encoder parameters are updated.
    """

    def __init__(
        self,
        encoder: BaseEncoder,
        teacher_model: nn.Module,
        student_model: nn.Module,
        config: DistillationConfig | None = None,
    ) -> None:
        self.encoder = encoder
        self.teacher = teacher_model
        self.student = student_model
        self.config = config or DistillationConfig()

        for param in self.teacher.parameters():
            param.requires_grad = False
        for param in self.student.parameters():
            param.requires_grad = False

        self.optimizer = torch.optim.AdamW(
            self.encoder.parameters(),
            lr=self.config.learning_rate,
        )

    def train_step(
        self,
        full_embeddings: torch.Tensor,
        verbatim_embeddings: torch.Tensor,
        compressible_embeddings: torch.Tensor,
    ) -> DistillationStepResult:
        """Run one training step.

        Args:
            full_embeddings: Shape [batch, full_seq, d_model] — teacher input.
            verbatim_embeddings: Shape [batch, verb_seq, d_model] — kept spans.
            compressible_embeddings: Shape [batch, comp_seq, d_model] — to compress.

        Returns:
            DistillationStepResult with loss values.
        """
        self.optimizer.zero_grad()

        patch_tokens = self.encoder.encode(compressible_embeddings)
        student_input = torch.cat([patch_tokens, verbatim_embeddings], dim=1)

        with torch.no_grad():
            teacher_out = self.teacher(inputs_embeds=full_embeddings)
        student_out = self.student(inputs_embeds=student_input)

        logit_loss = self._logit_loss(teacher_out.logits, student_out.logits)

        hidden_loss = torch.tensor(0.0, device=full_embeddings.device)
        if (
            self.config.hidden_weight > 0
            and hasattr(teacher_out, "hidden_states")
            and teacher_out.hidden_states is not None
        ):
            hidden_loss = self._hidden_loss(
                teacher_out.hidden_states,
                student_out.hidden_states,
            )

        loss = (
            self.config.logit_weight * logit_loss
            + self.config.hidden_weight * hidden_loss
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.encoder.parameters(),
            self.config.max_grad_norm,
        )
        self.optimizer.step()

        return DistillationStepResult(
            loss=loss.item(),
            logit_loss=logit_loss.item(),
            hidden_loss=hidden_loss.item(),
        )

    def train_epoch(self, dataloader: DataLoader[Any]) -> float:
        """Run one epoch over a dataloader.

        Each batch must be a dict with keys:
        'full_embeddings', 'verbatim_embeddings', 'compressible_embeddings'.

        Returns:
            Average loss for the epoch.
        """
        total_loss = 0.0
        count = 0
        for batch in dataloader:
            result = self.train_step(
                full_embeddings=batch["full_embeddings"],
                verbatim_embeddings=batch["verbatim_embeddings"],
                compressible_embeddings=batch["compressible_embeddings"],
            )
            total_loss += result.loss
            count += 1
        return total_loss / max(count, 1)

    @staticmethod
    def _logit_loss(
        teacher_logits: torch.Tensor,
        student_logits: torch.Tensor,
    ) -> torch.Tensor:
        min_len = min(teacher_logits.size(1), student_logits.size(1))
        t = teacher_logits[:, -min_len:, :]
        s = student_logits[:, -min_len:, :]
        return functional.kl_div(
            functional.log_softmax(s, dim=-1),
            functional.softmax(t, dim=-1),
            reduction="batchmean",
        )

    def _hidden_loss(
        self,
        teacher_hidden: tuple[torch.Tensor, ...],
        student_hidden: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        loss = torch.tensor(0.0, device=teacher_hidden[0].device)
        for layer_idx in self.config.hidden_layers:
            t = teacher_hidden[layer_idx]
            s = student_hidden[layer_idx]
            min_len = min(t.size(1), s.size(1))
            loss = loss + functional.mse_loss(s[:, -min_len:, :], t[:, -min_len:, :])
        return loss / max(len(self.config.hidden_layers), 1)
