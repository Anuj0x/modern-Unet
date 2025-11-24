"""
Advanced loss functions for semantic segmentation.

This module provides comprehensive loss functions optimized for medical and
natural image segmentation tasks, including Dice loss, Focal loss, Tversky loss,
and their combinations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from ..config.training_config import LossConfig


class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation tasks.

    The Dice coefficient measures overlap between predicted and target masks,
    and Dice Loss is 1 - Dice coefficient.
    """

    def __init__(self, smooth: float = 1e-6, reduction: str = "mean"):
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predicted segmentation mask (B, C, H, W)
            target: Ground truth mask (B, C, H, W) or (B, H, W) for binary
        Returns:
            Dice loss value
        """
        if pred.dim() == 4 and target.dim() == 4:
            # Multi-class case
            return self.multiclass_dice_loss(pred, target)
        elif pred.dim() == 4 and target.dim() == 3:
            # Binary case with logits
            pred = torch.sigmoid(pred)
            pred = pred.squeeze(1)  # Remove class dimension
            return self.binary_dice_loss(pred, target.float())
        else:
            raise ValueError(f"Unsupported tensor shapes: pred {pred.shape}, target {target.shape}")

    def binary_dice_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Binary Dice loss."""
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        intersection = (pred_flat * target_flat).sum()
        pred_sum = pred_flat.sum()
        target_sum = target_flat.sum()

        dice = (2. * intersection + self.smooth) / (pred_sum + target_sum + self.smooth)
        loss = 1 - dice

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss

    def multiclass_dice_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Multi-class Dice loss."""
        # Convert logits to probabilities
        pred = F.softmax(pred, dim=1)

        # Flatten all dimensions except class
        pred_flat = pred.view(pred.size(0), pred.size(1), -1)
        target_flat = target.view(target.size(0), target.size(1), -1)

        # Compute Dice for each class
        intersection = (pred_flat * target_flat).sum(dim=2)
        pred_sum = pred_flat.sum(dim=2)
        target_sum = target_flat.sum(dim=2)

        dice = (2. * intersection + self.smooth) / (pred_sum + target_sum + self.smooth)

        # Average over classes, then over batch
        dice = dice.mean(dim=1)  # Average over classes
        loss = 1 - dice

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance in segmentation.

    Focal loss down-weights easy examples and focuses on hard examples.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predicted logits (B, C, H, W)
            target: Ground truth mask (B, H, W) for binary or (B, C, H, W) for multi-class
        """
        if pred.dim() == 4 and target.dim() == 3:
            # Binary case
            pred = torch.sigmoid(pred).squeeze(1)
            target = target.float()

            bce_loss = F.binary_cross_entropy(pred, target, reduction="none")
            pt = torch.exp(-bce_loss)
            focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss

        elif pred.dim() == 4 and target.dim() == 4:
            # Multi-class case
            pred = F.softmax(pred, dim=1)
            target = target.float()

            # Convert target to one-hot if needed
            if target.size(1) == 1:
                target = torch.zeros_like(pred).scatter_(1, target.long(), 1)

            # Compute focal loss for each class
            focal_loss = -self.alpha * target * (1 - pred) ** self.gamma * torch.log(pred + 1e-8)
            focal_loss = focal_loss.sum(dim=1)  # Sum over classes
        else:
            raise ValueError(f"Unsupported tensor shapes: pred {pred.shape}, target {target.shape}")

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


class TverskyLoss(nn.Module):
    """
    Tversky Loss - generalization of Dice Loss and Jaccard Loss.

    Tversky loss allows controlling false positives and false negatives
    with alpha and beta parameters.
    """

    def __init__(self, alpha: float = 0.5, beta: float = 0.5, smooth: float = 1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predicted probabilities (B, C, H, W)
            target: Ground truth mask (B, C, H, W)
        """
        # Flatten
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        # True positives, false positives, false negatives
        tp = (pred_flat * target_flat).sum()
        fp = ((1 - target_flat) * pred_flat).sum()
        fn = (target_flat * (1 - pred_flat)).sum()

        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        loss = 1 - tversky

        return loss


class CombinedLoss(nn.Module):
    """
    Combined loss function that combines multiple losses.

    Supports weighted combination of Dice, BCE, Focal, and Tversky losses.
    """

    def __init__(self, config: LossConfig):
        super().__init__()
        self.config = config

        # Initialize loss functions based on config
        self.losses = {}

        if "dice" in config.name or config.dice_weight > 0:
            self.losses["dice"] = DiceLoss(smooth=config.smooth)

        if "bce" in config.name or config.bce_weight > 0:
            self.losses["bce"] = nn.BCEWithLogitsLoss(reduction="mean")

        if "focal" in config.name:
            self.losses["focal"] = FocalLoss(
                alpha=config.focal_alpha,
                gamma=config.focal_gamma
            )

        if "tversky" in config.name:
            self.losses["tversky"] = TverskyLoss(
                alpha=config.tversky_alpha,
                beta=config.tversky_beta,
                smooth=config.smooth
            )

        if not self.losses:
            raise ValueError(f"No valid losses found in config.name: {config.name}")

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute combined loss."""
        total_loss = 0.0
        loss_components = {}

        for loss_name, loss_fn in self.losses.items():
            if loss_name == "dice":
                # Dice expects probabilities, so apply sigmoid for binary case
                if pred.size(1) == 1 and target.dim() == 3:
                    dice_pred = torch.sigmoid(pred)
                    loss_value = loss_fn(dice_pred, target)
                else:
                    loss_value = loss_fn(pred, target)
                total_loss += self.config.dice_weight * loss_value
                loss_components["dice"] = loss_value.item()

            elif loss_name == "bce":
                # BCE expects logits
                bce_pred = pred
                if pred.size(1) > 1:
                    # For multi-class, convert to binary classification per pixel
                    bce_pred = pred.view(-1, pred.size(1))
                    bce_target = target.view(-1, target.size(1))
                else:
                    bce_pred = pred.squeeze(1)
                    bce_target = target.float()

                loss_value = loss_fn(bce_pred, bce_target)
                total_loss += self.config.bce_weight * loss_value
                loss_components["bce"] = loss_value.item()

            elif loss_name == "focal":
                loss_value = loss_fn(pred, target)
                total_loss += loss_value  # Focal weight handled internally
                loss_components["focal"] = loss_value.item()

            elif loss_name == "tversky":
                # Tversky expects probabilities
                tversky_pred = torch.sigmoid(pred) if pred.size(1) == 1 else F.softmax(pred, dim=1)
                loss_value = loss_fn(tversky_pred, target.float())
                total_loss += loss_value  # Tversky weight handled in config if needed
                loss_components["tversky"] = loss_value.item()

        # Store loss components for logging
        self.last_loss_components = loss_components

        return total_loss


def get_loss_function(config: LossConfig) -> nn.Module:
    """Factory function to create loss function from configuration."""
    if config.name == "dice":
        return DiceLoss(smooth=config.smooth)
    elif config.name == "bce":
        return nn.BCEWithLogitsLoss()
    elif config.name == "focal":
        return FocalLoss(alpha=config.focal_alpha, gamma=config.focal_gamma)
    elif config.name == "tversky":
        return TverskyLoss(alpha=config.tversky_alpha, beta=config.tversky_beta, smooth=config.smooth)
    elif config.name == "dice_bce":
        return CombinedLoss(config)
    elif config.name == "combined":
        return CombinedLoss(config)
    else:
        raise ValueError(f"Unknown loss function: {config.name}")


# Convenient aliases for backward compatibility
dice_loss = DiceLoss()
focal_loss = FocalLoss()
bce_loss = nn.BCEWithLogitsLoss()
tversky_loss = TverskyLoss()
