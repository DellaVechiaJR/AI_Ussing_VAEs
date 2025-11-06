# VAE MNIST

Projeto mínimo em Python que treina um Variational Autoencoder (VAE) convolucional no dataset MNIST utilizando PyTorch.

## Estrutura

- `vae.py`: implementação dos módulos `Encoder`, `Decoder`, `VAE`, funções de perda e utilitários de geração.
- `train.py`: script de treino com argparse e geração de visualizações.
- `utils.py`: funções auxiliares para salvar imagens e controlar o warm-up do termo KL.
- `requirements.txt`: dependências mínimas do projeto.
- `outputs/`: diretório onde as imagens geradas durante o treino são salvas.

## Instalação

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

## Execução

```bash
python train.py --epochs 15 --batch_size 128 --latent_dim 16
```

Os principais argumentos podem ser consultados com `python train.py --help`. Após cada época, as imagens de amostras aleatórias, reconstruções e interpolações são salvas na pasta `./outputs/`.
