#!/usr/bin/env python
"""Train Level 1: Molecular Spectra Predictor"""

import hydra
from omegaconf import DictConfig, OmegaConf
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from lightning.pytorch.loggers import WandbLogger
import torch
from torch.utils.data import DataLoader

from astrochem_net.models.level1_spectra import Level1SpectraModel, create_level1_model
from astrochem_net.data.datasets import SpectralDataset, get_dataloader
from astrochem_net.training.trainers import get_trainer, ProgressiveTrainer


@hydra.main(version_base=None, config_path="../configs", config_name="level1_spectra")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))

    # Set seed
    L.seed_everything(42)

    # Model
    model = create_level1_model(OmegaConf.to_container(cfg.model, resolve=True))

    # Data
    train_dataset = SpectralDataset(cfg.data.train_path, split="train")
    val_dataset = SpectralDataset(cfg.data.val_path, split="val")

    train_loader = get_dataloader(train_dataset, batch_size=cfg.training.batch_size, shuffle=True, num_workers=cfg.data.num_workers)
    val_loader = get_dataloader(val_dataset, batch_size=cfg.training.batch_size, shuffle=False, num_workers=cfg.data.num_workers)

    # Trainer
    trainer_module = get_trainer(1, model, OmegaConf.to_container(cfg.training, resolve=True))

    # Callbacks
    callbacks = [
        ModelCheckpoint(
            dirpath="checkpoints/level1",
            filename="level1-{epoch:02d}-{val/total:.4f}",
            monitor="val/total",
            mode="min",
            save_top_k=3,
            save_last=True,
        ),
        LearningRateMonitor(logging_interval="step"),
        EarlyStopping(monitor="val/total", patience=20, mode="min"),
    ]

    # Logger
    logger = WandbLogger(
        project=cfg.logging.project,
        tags=cfg.logging.tags,
        config=OmegaConf.to_container(cfg, resolve=True),
    )

    # Lightning Trainer
    trainer = L.Trainer(
        max_steps=cfg.training.max_steps,
        accelerator="auto",
        devices="auto",
        precision="16-mixed",
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=50,
        val_check_interval=0.25,
        gradient_clip_val=cfg.training.gradient_clip,
    )

    trainer.fit(trainer_module, train_loader, val_loader)


if __name__ == "__main__":
    main()