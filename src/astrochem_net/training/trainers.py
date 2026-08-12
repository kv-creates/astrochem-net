"""
Training Modules and Loss Functions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import WandbLogger


class SpectraLoss(nn.Module):
    """Multi-component loss for spectra prediction."""

    def __init__(
        self,
        mse_weight: float = 1.0,
        peak_weight: float = 0.5,
        smooth_weight: float = 0.1,
        perceptual_weight: float = 0.2,
    ):
        super().__init__()
        self.mse_weight = mse_weight
        self.peak_weight = peak_weight
        self.smooth_weight = smooth_weight
        self.perceptual_weight = perceptual_weight

    def forward(
        self,
        pred: Dict[str, torch.Tensor],
        target: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        losses = {}

        # MSE on full spectra
        losses["mse"] = F.mse_loss(pred["spectra"], target["spectra"])

        # Peak detection loss (BCE on peak locations)
        losses["peak"] = F.binary_cross_entropy_with_logits(
            pred["peaks"], target["peaks"]
        )

        # Smoothness regularization
        pred_diff = pred["spectra"][:, :, 1:] - pred["spectra"][:, :, :-1]
        target_diff = target["spectra"][:, :, 1:] - target["spectra"][:, :, :-1]
        losses["smooth"] = F.mse_loss(pred_diff, target_diff)

        # Perceptual: match peak positions and intensities
        pred_peaks = pred["spectra"] * torch.sigmoid(pred["peaks"])
        target_peaks = target["spectra"] * target["peaks"]
        losses["perceptual"] = F.mse_loss(pred_peaks, target_peaks)

        # Total loss
        total = (
            self.mse_weight * losses["mse"] +
            self.peak_weight * losses["peak"] +
            self.smooth_weight * losses["smooth"] +
            self.perceptual_weight * losses["perceptual"]
        )
        losses["total"] = total

        return losses


class PathwayLoss(nn.Module):
    """Loss for reaction pathway prediction."""

    def __init__(
        self,
        rate_weight: float = 1.0,
        step_weight: float = 1.0,
        stop_weight: float = 0.5,
        type_weight: float = 0.5,
    ):
        super().__init__()
        self.rate_weight = rate_weight
        self.step_weight = step_weight
        self.stop_weight = stop_weight
        self.type_weight = type_weight

    def forward(
        self,
        pred: Dict,
        target: Dict,
    ) -> Dict[str, torch.Tensor]:
        losses = {}

        # Rate prediction (log space)
        pred_rates = pred["predicted_rates"]
        true_rates = target["rates"]
        losses["rate"] = F.mse_loss(torch.log(pred_rates + 1e-8), torch.log(true_rates + 1e-8))

        # Pathway steps
        if "pathway" in pred:
            pathway_pred = pred["pathway"]
            # Would compare with ground truth pathways
            # Simplified: just use stop probability
            stop_probs = torch.cat([p["stop_prob"] for p in pathway_pred], dim=1)
            target_stops = target.get("stops", torch.ones_like(stop_probs))
            losses["stop"] = F.binary_cross_entropy(stop_probs, target_stops)

        total = self.rate_weight * losses["rate"]
        if "stop" in losses:
            total += self.stop_weight * losses["stop"]

        losses["total"] = total
        return losses


class DiffusionLoss(nn.Module):
    """Loss for diffusion model (Level 3)."""

    def __init__(
        self,
        noise_weight: float = 1.0,
        property_weight: float = 0.1,
        vlb_weight: float = 0.01,
    ):
        super().__init__()
        self.noise_weight = noise_weight
        self.property_weight = property_weight
        self.vlb_weight = vlb_weight

    def forward(
        self,
        pred: Dict,
        target: Dict,
    ) -> Dict[str, torch.Tensor]:
        losses = {}

        # Noise prediction loss (main diffusion objective)
        losses["noise"] = F.mse_loss(pred["pred_noise"], target["true_noise"])

        # Property prediction loss
        if "properties" in pred and "target_properties" in target:
            prop_loss = 0
            for key in pred["properties"]:
                if key in target["target_properties"]:
                    prop_loss += F.mse_loss(pred["properties"][key], target["target_properties"][key])
            losses["property"] = prop_loss

        # Variational lower bound (simplified)
        losses["vlb"] = losses["noise"]  # Placeholder

        total = (
            self.noise_weight * losses["noise"] +
            self.property_weight * losses.get("property", 0) +
            self.vlb_weight * losses["vlb"]
        )
        losses["total"] = total

        return losses


class ChiralityLoss(nn.Module):
    """
    Physics-informed loss for chirality prediction (Level 4).
    Incorporates known physical constraints.
    """

    def __init__(
        self,
        ee_weight: float = 1.0,
        mechanism_weight: float = 0.5,
        physics_weight: float = 0.3,
        consistency_weight: float = 0.2,
    ):
        super().__init__()
        self.ee_weight = ee_weight
        self.mechanism_weight = mechanism_weight
        self.physics_weight = physics_weight
        self.consistency_weight = consistency_weight

    def forward(
        self,
        pred: Dict,
        target: Dict,
    ) -> Dict[str, torch.Tensor]:
        losses = {}

        # Main EE prediction
        losses["ee"] = F.mse_loss(pred["final_ee"], target["ee"])

        # Mechanism contribution matching
        if "mechanism_targets" in target:
            mech_loss = F.mse_loss(
                pred["mechanism_contributions"],
                target["mechanism_targets"]
            )
            losses["mechanism"] = mech_loss

        # Physics consistency: weak force contribution should be tiny
        weak_contrib = pred["mechanism_contributions"][:, 2]  # Index 2 = weak force
        losses["physics_weak"] = F.mse_loss(weak_contrib, torch.zeros_like(weak_contrib))

        # Consistency: weights should sum to 1
        weight_sum = pred["mechanism_weights"].sum(dim=1)
        losses["consistency"] = F.mse_loss(weight_sum, torch.ones_like(weight_sum))

        # Sign consistency: PVED should match weak force sign
        if "pved_sign" in target:
            pred_sign = torch.sign(pred["mechanism_details"]["weak_force"]["pved_eV"])
            losses["sign_consistency"] = F.mse_loss(pred_sign, target["pved_sign"])

        total = (
            self.ee_weight * losses["ee"] +
            self.mechanism_weight * losses.get("mechanism", 0) +
            self.physics_weight * losses["physics_weak"] +
            self.consistency_weight * losses["consistency"]
        )
        losses["total"] = total

        return losses


class ProgressiveTrainer(L.LightningModule):
    """
    Progressive trainer that can train all four levels.
    Each level builds on the previous.
    """

    def __init__(
        self,
        model: nn.Module,
        level: int,
        loss_fn: nn.Module,
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
        warmup_steps: int = 1000,
        max_steps: int = 100000,
    ):
        super().__init__()
        self.model = model
        self.level = level
        self.loss_fn = loss_fn
        self.lr = lr
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps

        self.save_hyperparameters(ignore=["model", "loss_fn"])

    def forward(self, batch):
        return self.model(batch)

    def training_step(self, batch, batch_idx):
        pred = self.model(batch)
        losses = self.loss_fn(pred, batch)

        for key, val in losses.items():
            self.log(f"train/{key}", val, prog_bar=(key == "total"))

        return losses["total"]

    def validation_step(self, batch, batch_idx):
        pred = self.model(batch)
        losses = self.loss_fn(pred, batch)

        for key, val in losses.items():
            self.log(f"val/{key}", val, prog_bar=(key == "total"))

        return losses["total"]

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.lr,
            total_steps=self.max_steps,
            pct_start=self.warmup_steps / self.max_steps,
            anneal_strategy="cos",
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }


def get_trainer(level: int, model: nn.Module, config: dict) -> ProgressiveTrainer:
    """Factory for level-specific trainers."""
    loss_fns = {
        1: SpectraLoss,
        2: PathwayLoss,
        3: DiffusionLoss,
        4: ChiralityLoss,
    }

    loss_fn = loss_fns[level](**config.get("loss_kwargs", {}))

    return ProgressiveTrainer(
        model=model,
        level=level,
        loss_fn=loss_fn,
        lr=config.get("lr", 1e-4),
        weight_decay=config.get("weight_decay", 1e-5),
        warmup_steps=config.get("warmup_steps", 1000),
        max_steps=config.get("max_steps", 100000),
    )