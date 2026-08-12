#!/usr/bin/env python
"""Train Level 4: Chirality Origin Predictor (Award-Winning)"""

import hydra
from omegaconf import DictConfig, OmegaConf
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from lightning.pytorch.loggers import WandbLogger
from torch.utils.data import DataLoader

from astrochem_net.models.level4_chirality import ChiralityOriginModel, create_level4_model
from astrochem_net.data.datasets import ChiralityDataset, get_dataloader
from astrochem_net.training.trainers import get_trainer


@hydra.main(version_base=None, config_path="../configs", config_name="level4_chirality")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    L.seed_everything(42)

    model = create_level4_model(OmegaConf.to_container(cfg.model, resolve=True))

    # Load or generate data
    if cfg.data.train_path and cfg.data.val_path:
        train_dataset = ChiralityDataset(cfg.data.train_path, split="train")
        val_dataset = ChiralityDataset(cfg.data.val_path, split="val")
    else:
        print("Generating synthetic training data...")
        train_dataset = ChiralityDataset(n_synthetic=cfg.data.n_synthetic)
        val_dataset = ChiralityDataset(n_synthetic=5000)

    train_loader = get_dataloader(train_dataset, batch_size=cfg.training.batch_size, shuffle=True, num_workers=cfg.data.num_workers)
    val_loader = get_dataloader(val_dataset, batch_size=cfg.training.batch_size, shuffle=False, num_workers=cfg.data.num_workers)

    trainer_module = get_trainer(4, model, OmegaConf.to_container(cfg.training, resolve=True))

    callbacks = [
        ModelCheckpoint(
            dirpath="checkpoints/level4",
            filename="level4-{epoch:02d}-{val/total:.4f}",
            monitor="val/total",
            mode="min",
            save_top_k=5,
            save_last=True,
        ),
        LearningRateMonitor(logging_interval="step"),
        EarlyStopping(monitor="val/total", patience=30, mode="min"),
    ]

    logger = WandbLogger(
        project=cfg.logging.project,
        tags=cfg.logging.tags,
        config=OmegaConf.to_container(cfg, resolve=True),
        notes="Chirality origin prediction - fundamental physics of homochirality",
    )

    trainer = L.Trainer(
        max_steps=cfg.training.max_steps,
        accelerator="auto",
        devices="auto",
        precision="16-mixed",
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=25,
        val_check_interval=0.1,
        gradient_clip_val=cfg.training.gradient_clip,
    )

    trainer.fit(trainer_module, train_loader, val_loader)

    # Final evaluation on known chiral molecules
    print("\n=== Final Evaluation ===")
    model.eval()
    from astrochem_net.data.datasets import ASTROCHEMICAL_CONDITIONS
    for mol_name in cfg.data.molecules:
        for region in cfg.data.regions:
            result = model.predict_chirality_origin(mol_name, region)
            print(f"{mol_name} in {region}: EE = {result['predicted_ee']:.4f}, "
                  f"dominant: {result['dominant_mechanism']}")


if __name__ == "__main__":
    main()