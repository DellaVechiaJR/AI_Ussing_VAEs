"""Funções auxiliares para o projeto de VAE."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch
from torchvision.utils import make_grid, save_image


# ---------------------------------------------------------------------------
# Funções para salvar imagens
# ---------------------------------------------------------------------------
def salvar_grade(tensor: torch.Tensor, caminho: str, nrow: int = 8) -> None:
    """Salva uma grade de imagens em ``caminho``.

    Args:
        tensor: Tensor ``(N, C, H, W)`` com valores em ``[0, 1]``.
        caminho: Caminho de saída do arquivo PNG.
        nrow: Quantas imagens por linha na grade.
    """

    grade = make_grid(tensor, nrow=nrow, padding=2, normalize=False)
    save_image(grade, caminho)


# ---------------------------------------------------------------------------
# Agendador de warm-up do termo KL
# ---------------------------------------------------------------------------
@dataclass
class BetaWarmup:
    """Agendador simples que aumenta ``beta`` linearmente até ``beta_max``."""

    beta_max: float
    warmup_epochs: int

    def __post_init__(self) -> None:
        if self.warmup_epochs <= 0:
            self.incremento = 0.0
        else:
            self.incremento = self.beta_max / float(self.warmup_epochs)
        self.valor = 0.0

    def __iter__(self) -> Iterator[float]:
        """Retorna um iterador infinito sobre os valores de beta."""

        while True:
            yield min(self.valor, self.beta_max)
            self.valor += self.incremento

    def passo(self) -> float:
        """Avança uma época e retorna o ``beta`` atual."""

        valor_atual = min(self.valor, self.beta_max)
        self.valor += self.incremento
        return valor_atual


__all__ = ["salvar_grade", "BetaWarmup"]