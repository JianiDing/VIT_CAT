"""
Training utilities for OIII ViT model.
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from typing import Dict, List, Tuple, Optional
import logging
import time
from tqdm import tqdm
import wandb

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Early stopping utility."""
    
    def __init__(self, patience: int = 15, min_delta: float = 0.001, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = float('inf') if mode == 'min' else float('-inf')
        self.counter = 0
        
    def __call__(self, score: float) -> bool:
        """
        Args:
            score: Current validation score
        Returns:
            True if training should be stopped
        """
        if self.mode == 'min':
            improved = score < (self.best_score - self.min_delta)
        else:
            improved = score > (self.best_score + self.min_delta)
        
        if improved:
            self.best_score = score
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


class MetricsCalculator:
    """Calculate various metrics for evaluation."""
    
    @staticmethod
    def calculate_iou(pred_boxes: torch.Tensor, gt_boxes: torch.Tensor) -> torch.Tensor:
        """Calculate IoU between predicted and ground truth bounding boxes."""
        # Ensure boxes are in format [x_min, y_min, x_max, y_max]
        pred_boxes = pred_boxes.clamp(0, 1)
        gt_boxes = gt_boxes.clamp(0, 1)

        pred_x1 = torch.min(pred_boxes[:, 0], pred_boxes[:, 2])
        pred_y1 = torch.min(pred_boxes[:, 1], pred_boxes[:, 3])
        pred_x2 = torch.max(pred_boxes[:, 0], pred_boxes[:, 2])
        pred_y2 = torch.max(pred_boxes[:, 1], pred_boxes[:, 3])

        gt_x1 = torch.min(gt_boxes[:, 0], gt_boxes[:, 2])
        gt_y1 = torch.min(gt_boxes[:, 1], gt_boxes[:, 3])
        gt_x2 = torch.max(gt_boxes[:, 0], gt_boxes[:, 2])
        gt_y2 = torch.max(gt_boxes[:, 1], gt_boxes[:, 3])
        
        # Calculate intersection
        x_min = torch.max(pred_x1, gt_x1)
        y_min = torch.max(pred_y1, gt_y1)
        x_max = torch.min(pred_x2, gt_x2)
        y_max = torch.min(pred_y2, gt_y2)
        
        # Calculate intersection area
        inter_w = torch.clamp(x_max - x_min, min=0)
        inter_h = torch.clamp(y_max - y_min, min=0)
        intersection = inter_w * inter_h
        
        # Calculate areas
        pred_w = torch.clamp(pred_x2 - pred_x1, min=0)
        pred_h = torch.clamp(pred_y2 - pred_y1, min=0)
        pred_area = pred_w * pred_h

        gt_w = torch.clamp(gt_x2 - gt_x1, min=0)
        gt_h = torch.clamp(gt_y2 - gt_y1, min=0)
        gt_area = gt_w * gt_h
        
        # Calculate union
        union = pred_area + gt_area - intersection
        union = torch.clamp(union, min=1e-6)
        
        # Calculate IoU
        iou = intersection / union
        return iou
    
    @staticmethod
    def calculate_classification_metrics(predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
        """Calculate classification metrics."""
        accuracy = accuracy_score(targets, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            targets, predictions, average='weighted', zero_division=0
        )
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }


class Trainer:
    """Training manager for OIII ViT model."""
    
    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        optimizer: optim.Optimizer,
        scheduler: Optional[optim.lr_scheduler._LRScheduler],
        device: torch.device,
        config: Dict,
        use_wandb: bool = True
    ):
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.use_wandb = use_wandb
        
        # Monitor val F1 (max) rather than val loss: with focal loss, val loss
        # and accuracy/F1 decouple (loss bottoms early while F1 keeps rising), so
        # loss-based early-stop/selection would stop too soon and save a weak
        # checkpoint. Configurable via training.monitor_metric / monitor_mode.
        self.monitor_metric = str(config['training'].get('monitor_metric', 'f1'))
        self.monitor_mode = str(config['training'].get('monitor_mode', 'max'))
        # Minimum epochs before early stopping may fire. Val F1 is noisy on small
        # val sets, so a lucky early spike can trip the patience counter and stop
        # training prematurely (e.g. a fold stopping at epoch 8). This floor forces
        # at least `min_epochs` of training. The best-by-F1 checkpoint is tracked
        # throughout, so a longer run never deploys a worse (overfit) model.
        self.min_epochs = int(config['training'].get('min_epochs', 0))

        # Initialize early stopping
        self.early_stopping = EarlyStopping(
            patience=config['training']['patience'],
            min_delta=config['training']['min_delta'],
            mode=self.monitor_mode
        )
        
        self.freeze_backbone_epochs = int(config['training'].get('freeze_backbone_epochs', 0))
        self._backbone_frozen = False

        prefix_cfg = str(config['training'].get('checkpoint_prefix', '') or '').strip()
        if prefix_cfg and not prefix_cfg.endswith('_'):
            prefix_cfg = f"{prefix_cfg}_"
        self.checkpoint_prefix = prefix_cfg

        if self.freeze_backbone_epochs > 0:
            self._set_backbone_trainable(False)
            self._backbone_frozen = True
            logger.info(
                "Freezing backbone parameters for the first %d epoch(s)",
                self.freeze_backbone_epochs
            )

        # Metrics calculator
        self.metrics_calc = MetricsCalculator()
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.val_metrics = []

    def _set_backbone_trainable(self, trainable: bool) -> None:
        """Enable/disable gradients for backbone parameters."""
        modules = []
        if hasattr(self.model, 'backbone'):
            modules.append(self.model.backbone)
        else:
            # Fallback for native ViT implementation
            for attr in ('patch_embed', 'blocks', 'norm'):
                if hasattr(self.model, attr):
                    modules.append(getattr(self.model, attr))

        if not modules:
            logger.warning("No identifiable backbone found to (un)freeze")
            return

        for module in modules:
            for param in module.parameters():
                param.requires_grad = trainable

        status = "unfrozen" if trainable else "frozen"
        logger.info("Backbone parameters %s", status)
        # Clearing any lingering grads avoids stale values when toggling
        self.optimizer.zero_grad(set_to_none=True)
        
    def train_epoch(self, train_loader) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        classification_loss = 0.0
        bbox_loss = 0.0
        iou_loss_total = 0.0
        
        progress_bar = tqdm(train_loader, desc="Training")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move batch to device
            images = batch['image'].to(self.device)
            scores = batch['score'].to(self.device)
            bboxes = batch['bbox'].to(self.device)
            bbox_centers = batch.get('bbox_center')
            bbox_masks = batch.get('bbox_mask')
            if bbox_masks is not None:
                bbox_masks = bbox_masks.to(self.device)
            if bbox_centers is not None:
                bbox_centers = bbox_centers.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            
            # Calculate loss
            targets = {'score': scores, 'bbox': bboxes}
            if bbox_masks is not None:
                targets['bbox_mask'] = bbox_masks
            if bbox_centers is not None:
                targets['bbox_center'] = bbox_centers
            losses = self.loss_fn(outputs, targets)
            
            # Backward pass
            losses['total_loss'].backward()
            self.optimizer.step()
            
            # Update metrics
            total_loss += losses['total_loss'].item()
            classification_loss += losses['classification_loss'].item()
            if 'bbox_loss' in losses:
                bbox_loss += losses['bbox_loss'].item()
            if 'iou_loss' in losses:
                iou_loss_total += losses['iou_loss'].item()
            
            # Update progress bar
            progress_bar.set_postfix({
                'Total Loss': f"{total_loss / (batch_idx + 1):.4f}",
                'Cls Loss': f"{classification_loss / (batch_idx + 1):.4f}",
                'BBox Loss': f"{bbox_loss / (batch_idx + 1):.4f}" if bbox_loss > 0 else "N/A",
                'IoU Loss': f"{iou_loss_total / (batch_idx + 1):.4f}" if iou_loss_total > 0 else "N/A"
            })
            
            # Log to wandb
            if self.use_wandb and batch_idx % self.config['logging']['log_frequency'] == 0:
                wandb.log({
                    'batch_total_loss': losses['total_loss'].item(),
                    'batch_classification_loss': losses['classification_loss'].item(),
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                })
                if 'bbox_loss' in losses:
                    wandb.log({'batch_bbox_loss': losses['bbox_loss'].item()})
                if 'iou_loss' in losses:
                    wandb.log({'batch_iou_loss': losses['iou_loss'].item()})
        
        # Calculate average losses
        avg_losses = {
            'total_loss': total_loss / len(train_loader),
            'classification_loss': classification_loss / len(train_loader),
            'bbox_loss': bbox_loss / len(train_loader) if bbox_loss > 0 else 0,
            'iou_loss': iou_loss_total / len(train_loader) if iou_loss_total > 0 else 0
        }
        
        return avg_losses
    
    def validate_epoch(self, val_loader) -> Dict[str, float]:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        classification_loss = 0.0
        bbox_loss = 0.0
        iou_loss_total = 0.0
        
        all_predictions = []
        all_targets = []
        all_ious = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                # Move batch to device
                images = batch['image'].to(self.device)
                scores = batch['score'].to(self.device)
                bboxes = batch['bbox'].to(self.device)
                bbox_centers = batch.get('bbox_center')
                bbox_masks = batch.get('bbox_mask')
                if bbox_masks is not None:
                    bbox_masks = bbox_masks.to(self.device)
                if bbox_centers is not None:
                    bbox_centers = bbox_centers.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                
                # Calculate loss
                targets = {'score': scores, 'bbox': bboxes}
                if bbox_masks is not None:
                    targets['bbox_mask'] = bbox_masks
                if bbox_centers is not None:
                    targets['bbox_center'] = bbox_centers
                losses = self.loss_fn(outputs, targets)
                
                # Update losses
                total_loss += losses['total_loss'].item()
                classification_loss += losses['classification_loss'].item()
                if 'bbox_loss' in losses:
                    bbox_loss += losses['bbox_loss'].item()
                if 'iou_loss' in losses:
                    iou_loss_total += losses['iou_loss'].item()
                
                # Collect predictions for metrics
                predictions = torch.argmax(outputs['classification'], dim=1)
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(scores.cpu().numpy().flatten())
                
                # Calculate IoU if regression is enabled
                if 'regression' in outputs:
                    positive_mask = (scores > 0)
                    if positive_mask.any():
                        ious = self.metrics_calc.calculate_iou(
                            outputs['regression'][positive_mask],
                            bboxes[positive_mask]
                        )
                        all_ious.extend(ious.cpu().numpy())
        
        # Calculate metrics
        classification_metrics = self.metrics_calc.calculate_classification_metrics(
            np.array(all_predictions), np.array(all_targets)
        )
        
        # Calculate average losses and metrics
        results = {
            'total_loss': total_loss / len(val_loader),
            'classification_loss': classification_loss / len(val_loader),
            'bbox_loss': bbox_loss / len(val_loader) if bbox_loss > 0 else 0,
            'iou_loss': iou_loss_total / len(val_loader) if iou_loss_total > 0 else 0,
            **classification_metrics
        }
        
        if all_ious:
            results['mean_iou'] = np.mean(all_ious)
        
        return results
    
    def save_checkpoint(self, epoch: int, metrics: Dict[str, float], filepath: str):
        """Save model checkpoint atomically so interruptions cannot corrupt it."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'metrics': metrics,
            'config': self.config
        }
        temp_path = f"{filepath}.tmp"
        try:
            torch.save(checkpoint, temp_path)
            os.replace(temp_path, filepath)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        logger.info(f"Checkpoint saved: {filepath}")
    
    def load_checkpoint(self, filepath: str) -> Dict[str, float]:
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        logger.info(f"Checkpoint loaded: {filepath}")
        return checkpoint['metrics']
    
    def train(self, train_loader, val_loader, num_epochs: int, save_dir: str) -> Dict[str, List[float]]:
        """Main training loop."""
        logger.info(f"Starting training for {num_epochs} epochs")

        best_monitor = float('-inf') if self.monitor_mode == 'max' else float('inf')

        for epoch in range(num_epochs):
            epoch_start_time = time.time()

            if self.freeze_backbone_epochs > 0 and epoch == self.freeze_backbone_epochs and self._backbone_frozen:
                self._set_backbone_trainable(True)
                self._backbone_frozen = False
                logger.info("Backbone unfrozen; resuming joint training")
            
            # Training
            train_metrics = self.train_epoch(train_loader)
            self.train_losses.append(train_metrics['total_loss'])
            
            # Validation
            val_metrics = self.validate_epoch(val_loader)
            self.val_losses.append(val_metrics['total_loss'])
            self.val_metrics.append(val_metrics)
            
            # Update learning rate
            if self.scheduler:
                self.scheduler.step()
            
            # Calculate epoch time
            epoch_time = time.time() - epoch_start_time
            
            # Log epoch results
            logger.info(f"Epoch {epoch + 1}/{num_epochs}")
            logger.info(f"  Train Loss: {train_metrics['total_loss']:.4f}")
            logger.info(f"  Val Loss: {val_metrics['total_loss']:.4f}")
            logger.info(f"  Val Accuracy: {val_metrics['accuracy']:.4f}")
            logger.info(f"  Val F1: {val_metrics['f1']:.4f}")
            if train_metrics.get('bbox_loss', 0) or train_metrics.get('iou_loss', 0):
                logger.info(
                    "  Train BBox Loss: %.4f | Train IoU Loss: %.4f",
                    train_metrics.get('bbox_loss', 0.0),
                    train_metrics.get('iou_loss', 0.0)
                )
            if val_metrics.get('bbox_loss', 0) or val_metrics.get('iou_loss', 0):
                logger.info(
                    "  Val BBox Loss: %.4f | Val IoU Loss: %.4f",
                    val_metrics.get('bbox_loss', 0.0),
                    val_metrics.get('iou_loss', 0.0)
                )
            if 'mean_iou' in val_metrics:
                logger.info(f"  Val Mean IoU: {val_metrics['mean_iou']:.4f}")
            logger.info(f"  Epoch time: {epoch_time:.2f}s")
            
            # Log to wandb
            if self.use_wandb:
                log_dict = {
                    'epoch': epoch + 1,
                    'train_loss': train_metrics['total_loss'],
                    'val_loss': val_metrics['total_loss'],
                    'val_accuracy': val_metrics['accuracy'],
                    'val_f1': val_metrics['f1'],
                    'epoch_time': epoch_time
                }
                if train_metrics.get('bbox_loss', 0):
                    log_dict['train_bbox_loss'] = train_metrics['bbox_loss']
                if train_metrics.get('iou_loss', 0):
                    log_dict['train_iou_loss'] = train_metrics['iou_loss']
                if val_metrics.get('bbox_loss', 0):
                    log_dict['val_bbox_loss'] = val_metrics['bbox_loss']
                if val_metrics.get('iou_loss', 0):
                    log_dict['val_iou_loss'] = val_metrics['iou_loss']
                if 'mean_iou' in val_metrics:
                    log_dict['val_mean_iou'] = val_metrics['mean_iou']
                
                wandb.log(log_dict)
            
            # Save best model by the monitored metric (val F1 by default)
            current = val_metrics.get(self.monitor_metric, val_metrics['total_loss'])
            improved = current > best_monitor if self.monitor_mode == 'max' else current < best_monitor
            if improved:
                best_monitor = current
                best_model_path = os.path.join(save_dir, f"{self.checkpoint_prefix}best_model.pth")
                self.save_checkpoint(epoch + 1, val_metrics, best_model_path)
            
            # Save regular checkpoint
            if (epoch + 1) % self.config['logging']['save_frequency'] == 0:
                checkpoint_path = os.path.join(save_dir, f"{self.checkpoint_prefix}checkpoint_epoch_{epoch + 1}.pth")
                self.save_checkpoint(epoch + 1, val_metrics, checkpoint_path)
            
            # Early stopping check (on the monitored metric, val F1 by default).
            # Always update the patience counter, but only allow a stop once past
            # the min_epochs floor — prevents a noisy early F1 spike from ending
            # training prematurely.
            should_stop = self.early_stopping(val_metrics.get(self.monitor_metric, val_metrics['total_loss']))
            if should_stop and (epoch + 1) >= self.min_epochs:
                logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                break
        
        # Save final model
        final_model_path = os.path.join(save_dir, f"{self.checkpoint_prefix}final_model.pth")
        self.save_checkpoint(num_epochs, val_metrics, final_model_path)
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_metrics': self.val_metrics
        }


def create_optimizer_and_scheduler(model: nn.Module, config: Dict) -> Tuple[optim.Optimizer, Optional[optim.lr_scheduler._LRScheduler]]:
    """Create optimizer and learning rate scheduler."""
    
    # Create optimizer
    if config['training']['optimizer'].lower() == 'adamw':
        lr = float(config['training']['learning_rate'])
        weight_decay = float(config['training']['weight_decay'])
        optimizer = optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
    elif config['training']['optimizer'].lower() == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
    else:
        raise ValueError(f"Unsupported optimizer: {config['training']['optimizer']}")
    
    # Create scheduler
    scheduler = None
    if config['training']['scheduler'] == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(config['training']['num_epochs']),
            eta_min=float(config['training'].get('min_lr', 1e-6))
        )
    
    return optimizer, scheduler
