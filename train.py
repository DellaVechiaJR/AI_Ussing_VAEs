"""Script de treino para o VAE em MNIST."""
from __future__ import annotations

import argparse
import os

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from utils import BetaWarmup, salvar_grade
from vae import VAE, loss_vae


# ---------------------------------------------------------------------------
# Configuração de argumentos
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Treina um VAE convolucional em MNIST")
    parser.add_argument("--epochs", type=int, default=15, help="Número de épocas de treino")
    parser.add_argument("--batch_size", type=int, default=128, help="Tamanho do batch")
    parser.add_argument("--lr", type=float, default=1e-3, help="Taxa de aprendizado do Adam")
    parser.add_argument("--latent_dim", type=int, default=16, help="Dimensão do espaço latente")
    parser.add_argument("--beta_max", type=float, default=1.0, help="Valor final do beta do KL")
    parser.add_argument("--beta_warmup_epochs", type=int, default=5, help="Épocas para o warm-up do KL")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Dispositivo para treino (cuda ou cpu)",
    )
    parser.add_argument("--num_workers", type=int, default=2, help="Workers do DataLoader")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Funções auxiliares de treino
# ---------------------------------------------------------------------------

def preparar_dados(batch_size: int, num_workers: int) -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    val_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader


def treinar_epoch(model: VAE, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device, beta: float) -> tuple[float, float, float]:
    model.train()
    loss_total = 0.0
    loss_rec = 0.0
    loss_kl = 0.0

    for imagens, _ in loader:
        imagens = imagens.to(device)
        optimizer.zero_grad()

        recon, mu, logvar = model(imagens)
        _, rec_loss, kl_loss = loss_vae(recon, imagens, mu, logvar)
        loss = rec_loss + beta * kl_loss
        loss.backward()
        optimizer.step()

        loss_total += loss.item() * imagens.size(0)
        loss_rec += rec_loss.item() * imagens.size(0)
        loss_kl += kl_loss.item() * imagens.size(0)

    n = len(loader.dataset)
    return loss_total / n, loss_rec / n, loss_kl / n


def validar_epoch(model: VAE, loader: DataLoader, device: torch.device, beta: float) -> tuple[float, float, float]:
    model.eval()
    loss_total = 0.0
    loss_rec = 0.0
    loss_kl = 0.0

    with torch.no_grad():
        for imagens, _ in loader:
            imagens = imagens.to(device)
            recon, mu, logvar = model(imagens)
            _, rec_loss, kl_loss = loss_vae(recon, imagens, mu, logvar)
            loss = rec_loss + beta * kl_loss

            loss_total += loss.item() * imagens.size(0)
            loss_rec += rec_loss.item() * imagens.size(0)
            loss_kl += kl_loss.item() * imagens.size(0)

    n = len(loader.dataset)
    return loss_total / n, loss_rec / n, loss_kl / n


# ---------------------------------------------------------------------------
# Rotina principal de treino
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    os.makedirs("./outputs", exist_ok=True)

    train_loader, val_loader = preparar_dados(args.batch_size, args.num_workers)

    model = VAE(args.latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    beta_scheduler = BetaWarmup(beta_max=args.beta_max, warmup_epochs=args.beta_warmup_epochs)

    for epoch in range(1, args.epochs + 1):
        beta = min(beta_scheduler.valor, args.beta_max)

        train_loss, train_rec, train_kl = treinar_epoch(model, train_loader, optimizer, device, beta)
        val_loss, val_rec, val_kl = validar_epoch(model, val_loader, device, beta)

        beta_atual = beta_scheduler.passo()

        print(
            f"Epoch {epoch:02d} | beta={beta_atual:.3f} | "
            f"train_loss={train_loss:.4f} rec={train_rec:.4f} kl={train_kl:.4f} | "
            f"val_loss={val_loss:.4f} rec={val_rec:.4f} kl={val_kl:.4f}"
        )

        salvar_visualizacoes(model, val_loader, device, epoch)


def salvar_visualizacoes(model: VAE, val_loader: DataLoader, device: torch.device, epoch: int) -> None:
    """Gera e salva amostras, reconstruções e interpolações."""

    model.eval()
    batch = next(iter(val_loader))
    imagens, _ = batch
    imagens = imagens.to(device)

    with torch.no_grad():
        recon = model.reconstruir(imagens)

    amostras = model.gerar_amostras(n=64, device=device)
    salvar_grade(amostras, f"./outputs/amostras_aleatorias_epoch{epoch}.png", nrow=8)

    comparacao = torch.cat([imagens[:8].cpu(), recon[:8].cpu()], dim=0)
    salvar_grade(comparacao, f"./outputs/reconstrucao_epoch{epoch}.png", nrow=8)

    x1 = imagens[0:1]
    x2 = imagens[1:2]
    interpolacoes = model.interpolar(x1, x2, passos=10).cpu()
    salvar_grade(interpolacoes, f"./outputs/interpolacao_epoch{epoch}.png", nrow=10)


if __name__ == "__main__":
    main()