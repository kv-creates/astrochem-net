#!/usr/bin/env python
"""Train Level 2: Formation Pathways"""

import hydra
from omegaconf import DictConfig, OmegaConf
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from lightning.pytorch.loggers import WandbLogger

from astrochem_net.models.level2_pathways import Level2PathwayModel, create_level2_model
from astrochem_net.data.datasets import ReactionNetworkDataset, get_dataloader
from astrochem_net.training.trainers import get_trainer


@hydra.main(version_base=None, config_path="../configs", config_name="level2_pathways")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    L.seed_everything(42)

    model = create_level2_model(OmegaConf.to_container(cfg.model, resolve=True))

    train_dataset = ReactionNetworkDataset(cfg.data.train_path, split="train")
    val_dataset = ReactionNetworkDataset(cfg.data.val_path, split="val")

    train_loader = get_dataloader(train_dataset, batch_size=cfg.training.batch_size, shuffle=True, num_workers=cfg.data.num_workers)
    val_loader = get_dataloader(val_dataset, batch_size=cfg.training.batch_size, shuffle=False, num_workers=cfg.data.num_workers)

    trainer_module = get_trainer(2, model, OmegaConf.to_container(cfg.training, resolve=True))

    callbacks = [
        ModelCheckpoint(
            dirpath="checkpoints/level2",
            filename="level2-{epoch:02d}-{val/total:.4f}",
            monitor="val/total",
            mode="min",
            save_top_k=3,
            save_last=True,
        ),
        LearningRateMonitor(logging_interval="step"),
        EarlyStopping(monitor="val/total", patience=15, mode="min"),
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