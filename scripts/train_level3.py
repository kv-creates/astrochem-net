#!/usr/bin/env python
"""Train Level 3: Prebiotic Discovery"""

import hydra
from omegaconf import DictConfig, OmegaConf
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from lightning.pytorch.loggers import WandbLogger
from torch.utils.data import DataLoader

from astrochem_net.models.level3_prebiotic import Level3PrebioticModel, create_level3_model
from astrochem_net.data.datasets import PrebioticMoleculeDataset, get_dataloader
from astrochem_net.training.trainers import get_trainer


@hydra.main(version_base=None, config_path="../configs", config_name="level3_prebiotic")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    L.seed_everything(42)

    model = create_level3_model(OmegaConf.to_container(cfg.model, resolve=True))

    # Create datasets for each region
    train_datasets = []
    val_datasets = []
    for region in cfg.data.regions:
        train_datasets.append(PrebioticMoleculeDataset(region=region, n_samples=cfg.data.n_synthetic_per_region // len(cfg.data.regions)))
        val_datasets.append(PrebioticMoleculeDataset(region=region, n_samples=1000))

    from torch.utils.data import ConcatDataset
    train_dataset = ConcatDataset(train_datasets)
    val_dataset = ConcatDataset(val_datasets)

    train_loader = get_dataloader(train_dataset, batch_size=cfg.training.batch_size, shuffle=True, num_workers=cfg.data.num_workers)
    val_loader = get_dataloader(val_dataset, batch_size=cfg.training.batch_size, shuffle=False, num_workers=cfg.data.num_workers)

    trainer_module = get_trainer(3, model, OmegaConf.to_container(cfg.training, resolve=True))

    callbacks = [
        ModelCheckpoint(
            dirpath="checkpoints/level3",
            filename="level3-{epoch:02d}-{val/total:.4f}",
            monitor="val/total",
            mode="min",
            save_top_k=3,
            save_last=True,
        ),
        LearningRateMonitor(logging_interval="step"),
        EarlyStopping(monitor="val/total", patience=20, mode="min"),
    ]

    logger = WandbLogger(
        project=cfg.logging.project,
        tags=cfg.logging.tags,
        config=OmegaConf.to_container(cfg, resolve=True),
    )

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