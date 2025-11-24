"""
Advanced optimizers and learning rate schedulers for U-Net training.

This module provides comprehensive optimization utilities including:
- Multiple optimizer types with advanced configurations
- Sophisticated learning rate schedulers
- Learning rate finder functionality
- Gradient clipping and normalization
"""

import logging
import math
from typing import Dict, List, Optional, Tuple, Union, Callable

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from ..config.training_config import OptimizerConfig, SchedulerConfig

logger = logging.getLogger(__name__)


def create_optimizer(
    model: nn.Module,
    config: OptimizerConfig
) -> Optimizer:
    """
    Create optimizer from configuration.

    Args:
        model: PyTorch model
        config: Optimizer configuration

    Returns:
        Configured optimizer
    """
    # Separate parameters that need weight decay from those that don't
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Don't apply weight decay to bias and LayerNorm parameters
        if any(layer_type in name.lower() for layer_type in ['bias', 'layernorm', 'norm']):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {'params': decay_params, 'weight_decay': config.weight_decay},
        {'params': no_decay_params, 'weight_decay': 0.0}
    ]

    if config.name == "adam":
        optimizer = torch.optim.Adam(
            param_groups,
            lr=config.lr,
            betas=config.betas,
            eps=config.eps,
        )
    elif config.name == "adamw":
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=config.lr,
            weight_decay=config.weight_decay,
            betas=config.betas,
            eps=config.eps,
        )
    elif config.name == "sgd":
        if config.momentum is None:
            config.momentum = 0.9
        optimizer = torch.optim.SGD(
            param_groups,
            lr=config.lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    elif config.name == "rmsprop":
        optimizer = torch.optim.RMSprop(
            param_groups,
            lr=config.lr,
            weight_decay=config.weight_decay,
            momentum=config.momentum or 0.0,
        )
    else:
        raise ValueError(f"Unsupported optimizer: {config.name}")

    logger.info(
        f"Created {config.name.upper()} optimizer with lr={config.lr}, "
        f"weight_decay={config.weight_decay}"
    )

    return optimizer


class WarmupScheduler(_LRScheduler):
    """
    Learning rate scheduler with warmup support.

    Gradually increases learning rate from warmup_ratio to 1.0 over warmup_steps.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int = 0,
        warmup_ratio: float = 0.1,
        after_scheduler: Optional[_LRScheduler] = None,
    ):
        self.warmup_steps = warmup_steps
        self.warmup_ratio = warmup_ratio
        self.after_scheduler = after_scheduler
        self.finished_warmup = warmup_steps == 0

        super().__init__(optimizer)

    def get_lr(self) -> List[float]:
        if not self.finished_warmup:
            # Warmup phase
            if self.last_epoch < self.warmup_steps:
                warmup_factor = (
                    self.warmup_ratio +
                    (1.0 - self.warmup_ratio) * (self.last_epoch / self.warmup_steps)
                )
                return [base_lr * warmup_factor for base_lr in self.base_lrs]
            else:
                self.finished_warmup = True

        # After warmup, use the main scheduler
        if self.after_scheduler is not None:
            return self.after_scheduler.get_lr()
        else:
            return self.base_lrs

    def step(self, epoch: Optional[int] = None):
        if epoch is None:
            self.last_epoch += 1
        else:
            self.last_epoch = epoch

        if self.after_scheduler is not None:
            self.after_scheduler.step(epoch)

        self._update_lr()

    def state_dict(self) -> Dict:
        state = super().state_dict()
        if self.after_scheduler is not None:
            state['after_scheduler'] = self.after_scheduler.state_dict()
        return state

    def load_state_dict(self, state_dict: Dict):
        after_scheduler_state = state_dict.pop('after_scheduler', None)
        super().load_state_dict(state_dict)
        if after_scheduler_state is not None and self.after_scheduler is not None:
            self.after_scheduler.load_state_dict(after_scheduler_state)


class CosineWarmupScheduler(WarmupScheduler):
    """Cosine annealing scheduler with warmup."""

    def __init__(
        self,
        optimizer: Optimizer,
        total_steps: int,
        warmup_steps: int = 0,
        warmup_ratio: float = 0.1,
        min_lr_ratio: float = 0.0,
    ):
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio

        # Create cosine scheduler for after warmup
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_steps - warmup_steps,
            eta_min=min_lr_ratio,
        )

        super().__init__(optimizer, warmup_steps, warmup_ratio, cosine_scheduler)


def create_scheduler(
    optimizer: Optimizer,
    config: SchedulerConfig,
    total_steps: Optional[int] = None,
    steps_per_epoch: Optional[int] = None,
) -> Optional[_LRScheduler]:
    """
    Create learning rate scheduler from configuration.

    Args:
        optimizer: PyTorch optimizer
        config: Scheduler configuration
        total_steps: Total training steps (for some schedulers)
        steps_per_epoch: Steps per epoch (for epoch-based schedulers)

    Returns:
        Configured scheduler or None if no scheduling needed
    """

    if config.name == "cosine":
        if total_steps is None:
            raise ValueError("total_steps required for cosine scheduler")

        return CosineWarmupScheduler(
            optimizer,
            total_steps=total_steps,
            warmup_steps=config.warmup_steps or 0,
            warmup_ratio=config.warmup_ratio,
            min_lr_ratio=config.min_lr,
        )

    elif config.name == "cosine_warmup":
        if total_steps is None:
            raise ValueError("total_steps required for cosine_warmup scheduler")

        return CosineWarmupScheduler(
            optimizer,
            total_steps=total_steps,
            warmup_steps=config.warmup_steps or int(0.1 * total_steps),
            warmup_ratio=config.warmup_ratio,
            min_lr_ratio=config.min_lr,
        )

    elif config.name == "step":
        if config.step_size is None:
            config.step_size = steps_per_epoch or 30

        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config.step_size,
            gamma=config.gamma,
        )

    elif config.name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max" if config.name in ["dice", "accuracy"] else "min",
            factor=config.gamma,
            patience=config.patience,
            min_lr=config.min_lr,
        )

    elif config.name == "onecycle":
        if config.max_lr is None:
            raise ValueError("max_lr required for onecycle scheduler")

        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config.max_lr,
            total_steps=total_steps,
            pct_start=0.3,
            anneal_strategy=config.name,
            cycle_momentum=config.cycle_momentum,
            div_factor=25.0,
            final_div_factor=1e4,
        )

    elif config.name == "constant":
        return None  # No scheduling

    else:
        raise ValueError(f"Unsupported scheduler: {config.name}")


class GradientManager:
    """
    Advanced gradient management utilities.

    Provides gradient clipping, scaling, and accumulation functionality.
    """

    def __init__(
        self,
        clip_norm: Optional[float] = None,
        clip_value: Optional[float] = None,
        accumulation_steps: int = 1,
    ):
        self.clip_norm = clip_norm
        self.clip_value = clip_value
        self.accumulation_steps = accumulation_steps
        self.accumulation_counter = 0

    def clip_gradients(self, model: nn.Module) -> float:
        """
        Apply gradient clipping to model parameters.

        Returns:
            Total gradient norm (before clipping)
        """
        total_norm = 0.0

        if self.clip_norm is not None:
            total_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), self.clip_norm
            ).item()

        elif self.clip_value is not None:
            torch.nn.utils.clip_grad_value_(model.parameters(), self.clip_value)

        return total_norm

    def should_accumulate(self) -> bool:
        """Check if gradients should be accumulated."""
        return self.accumulation_steps > 1

    def step_and_accumulate(
        self,
        loss: torch.Tensor,
        optimizer: Optimizer,
        scaler: Optional[torch.cuda.amp.GradScaler] = None,
    ) -> bool:
        """
        Perform backward pass with optional gradient accumulation.

        Returns:
            True if optimizer step was performed, False if accumulating
        """
        # Scale loss for accumulation
        scaled_loss = loss / self.accumulation_steps

        # Backward pass
        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        self.accumulation_counter += 1

        # Check if we should update weights
        if self.accumulation_counter >= self.accumulation_steps:
            # Clip gradients
            self.clip_gradients(optimizer.param_groups[0]['params'] if hasattr(optimizer, 'param_groups') else None)

            # Optimizer step
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            optimizer.zero_grad()
            self.accumulation_counter = 0
            return True

        return False


class LRFinder:
    """
    Learning rate finder utility.

    Gradually increases learning rate to find optimal range for training.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        criterion: nn.Module,
        device: torch.device,
    ):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device

        # Store original state
        self.original_lr = optimizer.param_groups[0]['lr']
        self.original_state = optimizer.state_dict()

    def find(
        self,
        train_loader,
        start_lr: float = 1e-7,
        end_lr: float = 1.0,
        num_iter: int = 100,
        step_mode: str = "exp",
    ) -> Tuple[List[float], List[float]]:
        """
        Find optimal learning rate range.

        Returns:
            Tuple of (learning_rates, losses)
        """
        # Set up learning rate range
        if step_mode == "exp":
            lrs = [start_lr * (end_lr / start_lr) ** (i / (num_iter - 1)) for i in range(num_iter)]
        else:
            lrs = [start_lr + (end_lr - start_lr) * (i / (num_iter - 1)) for i in range(num_iter)]

        losses = []

        logger.info(f"Starting LR finder: {start_lr} -> {end_lr} over {num_iter} iterations")

        self.model.train()

        for i, (inputs, targets) in enumerate(train_loader):
            if i >= num_iter:
                break

            # Set current learning rate
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lrs[i]

            # Forward pass
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            losses.append(loss.item())

            # Early stopping if loss explodes
            if loss.item() > 10 * losses[0] if losses else float('inf'):
                logger.warning(f"Loss exploded at iteration {i}, stopping early")
                break

        # Restore original state
        self._restore_state()

        return lrs[:len(losses)], losses

    def _restore_state(self):
        """Restore original optimizer state."""
        self.optimizer.load_state_dict(self.original_state)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.original_lr

    @staticmethod
    def plot_lr_finder(lrs: List[float], losses: List[float], skip_start: int = 10, skip_end: int = 5):
        """Plot learning rate finder results and suggest optimal LR range."""
        import matplotlib.pyplot as plt

        # Skip beginning and end for better visualization
        if len(lrs) > skip_start + skip_end:
            lrs_plot = lrs[skip_start:-skip_end] if skip_end > 0 else lrs[skip_start:]
            losses_plot = losses[skip_start:-skip_end] if skip_end > 0 else losses[skip_start:]
        else:
            lrs_plot, losses_plot = lrs, losses

        plt.figure(figsize=(10, 6))
        plt.semilogx(lrs_plot, losses_plot)
        plt.xlabel('Learning Rate')
        plt.ylabel('Loss')
        plt.title('Learning Rate Finder')

        # Find steepest descent point
        gradients = torch.tensor(losses_plot[1:]) - torch.tensor(losses_plot[:-1])
        steepest_idx = torch.argmin(gradients).item()

        optimal_lr = lrs_plot[steepest_idx]
        plt.axvline(x=optimal_lr, color='r', linestyle='--',
                   label=f'Suggested LR: {optimal_lr:.2e}')

        plt.legend()
        plt.show()

        logger.info(f"Suggested learning rate: {optimal_lr:.2e}")

        return optimal_lr
