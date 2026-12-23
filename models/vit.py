"""
Vision Transformer model for OIII emission line detection.
Multi-task learning: classification (confidence score) + regression (bounding box).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, Sequence, Union
from pathlib import Path
import math
import logging
from torchvision.ops import generalized_box_iou_loss


class PositionalEmbedding2D(nn.Module):
    """2D positional embeddings for spectral data."""
    
    def __init__(self, embed_dim: int, height: int, width: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.height = height
        self.width = width
        
        # Create learnable positional embeddings
        self.pos_embed = nn.Parameter(torch.randn(1, height * width, embed_dim) * 0.02)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional embeddings to patch embeddings."""
        B, N, D = x.shape
        return x + self.pos_embed


class SpectralPatchEmbedding(nn.Module):
    """Convert spectral patches to embeddings."""
    
    def __init__(self, img_size: int = 224, patch_size: int = 16, in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        
        # Convolutional embedding
        self.projection = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        
        # Layer normalization
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) input images
        Returns:
            (B, N, embed_dim) patch embeddings
        """
        B, C, H, W = x.shape
        
        # Create patches and project to embedding dim
        x = self.projection(x)  # (B, embed_dim, H//patch_size, W//patch_size)
        x = x.flatten(2).transpose(1, 2)  # (B, N, embed_dim)
        x = self.norm(x)
        
        return x


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with spectral-aware modifications."""
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, N, embed_dim) input tokens
        Returns:
            (output, attention_weights)
        """
        B, N, C = x.shape
        
        # Generate queries, keys, values
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention computation
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)
        attn_weights = attn.mean(dim=1)  # Average across heads for visualization
        attn = self.dropout(attn)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        
        return x, attn_weights


class TransformerBlock(nn.Module):
    """Transformer encoder block."""
    
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, N, embed_dim) input tokens
        Returns:
            (output, attention_weights)
        """
        # Self-attention with residual connection
        attn_out, attn_weights = self.attn(self.norm1(x))
        x = x + attn_out
        
        # MLP with residual connection
        x = x + self.mlp(self.norm2(x))
        
        return x, attn_weights


class OIII_ViT(nn.Module):
    """Vision Transformer for OIII emission line detection."""
    
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        num_classes: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        use_regression: bool = True,
        bbox_head_dim: int = 128
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.use_regression = use_regression
        
        # Patch embedding
        self.patch_embed = SpectralPatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.n_patches
        
        # Class token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Positional embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        
        # Transformer encoder
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        
        # Final layer norm
        self.norm = nn.LayerNorm(embed_dim)
        
        # Classification head
        self.classification_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes)
        )
        
        # Regression head for bounding box prediction
        if use_regression:
            self.regression_head = nn.Sequential(
                nn.Linear(embed_dim, bbox_head_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(bbox_head_dim, bbox_head_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(bbox_head_dim // 2, 4)  # x_min, y_min, x_max, y_max
            )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        # Initialize positional embeddings
        torch.nn.init.trunc_normal_(self.pos_embed, std=0.02)
        torch.nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        # Initialize linear layers
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                torch.nn.init.zeros_(module.bias)
                torch.nn.init.ones_(module.weight)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: (B, C, H, W) input images
        Returns:
            Dictionary with 'classification', 'regression' (if enabled), and 'attention_weights'
        """
        B = x.shape[0]
        
        # Patch embedding
        x = self.patch_embed(x)  # (B, N, embed_dim)
        
        # Add class token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, embed_dim)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, N+1, embed_dim)
        
        # Add positional embedding
        x = x + self.pos_embed
        
        # Pass through transformer blocks
        attention_weights = []
        for block in self.blocks:
            x, attn = block(x)
            attention_weights.append(attn)
        
        # Final layer norm
        x = self.norm(x)
        
        # Use class token for predictions
        cls_output = x[:, 0]  # (B, embed_dim)
        
        # Classification
        classification_logits = self.classification_head(cls_output)
        
        outputs = {
            'classification': classification_logits,
            'attention_weights': attention_weights
        }
        
        # Regression (if enabled)
        if self.use_regression:
            bbox_pred = self.regression_head(cls_output)
            center = torch.sigmoid(bbox_pred[:, :2])
            size = torch.sigmoid(bbox_pred[:, 2:])
            size = torch.clamp(size, min=1e-3)
            half_size = size * 0.5
            xmin = torch.clamp(center[:, 0] - half_size[:, 0], 0.0, 1.0)
            ymin = torch.clamp(center[:, 1] - half_size[:, 1], 0.0, 1.0)
            xmax = torch.clamp(center[:, 0] + half_size[:, 0], 0.0, 1.0)
            ymax = torch.clamp(center[:, 1] + half_size[:, 1], 0.0, 1.0)
            bbox_xyxy = torch.stack([xmin, ymin, xmax, ymax], dim=1)
            bbox_center = torch.cat([center, size], dim=1)
            outputs['regression'] = bbox_xyxy
            outputs['regression_center'] = bbox_center
        
        return outputs


class OIII_ViT_Loss(nn.Module):
    """Combined loss function for multi-task learning."""
    
    def __init__(
        self,
        classification_weight: float = 1.0,
        bbox_weight: float = 0.5,
        iou_weight: float = 0.0,
        use_focal_loss: bool = True,
        focal_alpha: Union[float, Sequence[float]] = 0.25,
        focal_gamma: float = 2.0,
        class_weights: Optional[Sequence[float]] = None
    ):
        super().__init__()
        self.classification_weight = classification_weight
        self.bbox_weight = bbox_weight
        self.iou_weight = iou_weight
        self.use_focal_loss = use_focal_loss
        if isinstance(focal_alpha, (list, tuple)):
            self.register_buffer(
                "_focal_alpha_tensor",
                torch.tensor(focal_alpha, dtype=torch.float32),
            )
            self.focal_alpha = None
        else:
            self._focal_alpha_tensor = None
            self.focal_alpha = float(focal_alpha)
        self.focal_gamma = focal_gamma
        if class_weights is not None:
            weight_tensor = torch.tensor(class_weights, dtype=torch.float32)
            self.register_buffer("_class_weights_tensor", weight_tensor)
        else:
            self._class_weights_tensor = None
        
        # Standard cross-entropy loss
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')
        
        # Smooth L1 loss for bounding boxes
        self.bbox_loss = nn.SmoothL1Loss(reduction='none')
    
    def _get_sample_weights(self, targets: torch.Tensor) -> Optional[torch.Tensor]:
        """Return per-sample weights derived from class weights if provided."""
        if self._class_weights_tensor is None:
            return None
        return self._class_weights_tensor.to(targets.device)[targets]

    def focal_loss(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        sample_weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute focal loss to handle class imbalance."""
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        alpha = self.focal_alpha
        if self._focal_alpha_tensor is not None:
            alpha = self._focal_alpha_tensor.to(targets.device)[targets]
        focal_loss = alpha * (1 - pt) ** self.focal_gamma * ce_loss
        if sample_weights is not None:
            focal_loss = focal_loss * sample_weights
        return focal_loss.mean()
    
    def forward(self, predictions: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Args:
            predictions: Model outputs
            targets: Ground truth labels
        Returns:
            Dictionary with individual losses and total loss
        """
        losses = {}
        target_scores = targets['score'].view(-1)
        sample_weights = self._get_sample_weights(target_scores)
        bbox_mask = targets.get('bbox_mask')
        if bbox_mask is not None:
            bbox_mask = bbox_mask.view(-1).to(target_scores.device)

        # Classification loss
        if self.use_focal_loss:
            cls_loss = self.focal_loss(predictions['classification'], target_scores, sample_weights)
        else:
            ce_per_sample = self.ce_loss(predictions['classification'], target_scores)
            if sample_weights is not None:
                ce_per_sample = ce_per_sample * sample_weights
            cls_loss = ce_per_sample.mean()
        
        losses['classification_loss'] = cls_loss
        total_loss = self.classification_weight * cls_loss
        
        # Regression loss (if available)
        if 'regression' in predictions and 'bbox' in targets:
            pred_center = predictions.get('regression_center')
            target_boxes = targets['bbox']
            target_x1 = torch.min(target_boxes[:, 0], target_boxes[:, 2])
            target_x2 = torch.max(target_boxes[:, 0], target_boxes[:, 2])
            target_y1 = torch.min(target_boxes[:, 1], target_boxes[:, 3])
            target_y2 = torch.max(target_boxes[:, 1], target_boxes[:, 3])
            sorted_targets = torch.stack([target_x1, target_y1, target_x2, target_y2], dim=1)
            target_center = targets.get('bbox_center')
            if target_center is None:
                width = torch.clamp(sorted_targets[:, 2] - sorted_targets[:, 0], min=1e-4)
                height = torch.clamp(sorted_targets[:, 3] - sorted_targets[:, 1], min=1e-4)
                cx = (sorted_targets[:, 0] + sorted_targets[:, 2]) * 0.5
                cy = (sorted_targets[:, 1] + sorted_targets[:, 3]) * 0.5
                target_center = torch.stack([cx, cy, width, height], dim=1)

            if pred_center is None:
                raise ValueError("Predictions missing 'regression_center' for center-size loss")

            bbox_per_sample = self.bbox_loss(pred_center, target_center).mean(dim=1)
            if bbox_mask is not None:
                positive_mask = bbox_mask > 0.5
            else:
                positive_mask = target_scores > 0

            sorted_targets_pos = None
            if positive_mask.any():
                target_center = target_center[positive_mask]
                sorted_targets_pos = sorted_targets[positive_mask]
                bbox_per_sample = bbox_per_sample[positive_mask]
                if sample_weights is not None:
                    bbox_weights = sample_weights[positive_mask]
                    bbox_per_sample = bbox_per_sample * bbox_weights
                bbox_loss = bbox_per_sample.mean()
            else:
                bbox_loss = predictions['regression'].new_tensor(0.0)

            losses['bbox_loss'] = bbox_loss
            total_loss += self.bbox_weight * bbox_loss

            if self.iou_weight > 0.0:
                if positive_mask.any():
                    pred_boxes = predictions['regression'][positive_mask]
                    target_boxes_pos = sorted_targets_pos
                    iou_losses = generalized_box_iou_loss(
                        pred_boxes,
                        target_boxes_pos,
                        reduction='none'
                    )
                    if sample_weights is not None:
                        iou_losses = iou_losses * sample_weights[positive_mask]
                    iou_loss = iou_losses.mean()
                else:
                    iou_loss = predictions['regression'].new_tensor(0.0)

                losses['iou_loss'] = iou_loss
                total_loss += self.iou_weight * iou_loss
        
        losses['total_loss'] = total_loss
        return losses


logger = logging.getLogger(__name__)
def _build_timm_wrapper(model_cfg: Dict, in_channels: int, num_classes: int, use_regression: bool, bbox_head_dim: int, pooling: str = 'auto'):
    """Create a small wrapper that loads a timm model and adapts heads to our expected outputs.

    This keeps the external contract identical to OIII_ViT: forward(x) -> dict with
    'classification' logits and optional 'regression' bbox predictions.
    """
    try:
        import timm
    except Exception as e:
        raise ImportError("timm is required to use model.use_timm; please install timm (pip install timm)") from e

    timm_name = model_cfg.get('timm_name')
    pretrained = bool(model_cfg.get('pretrained', True))
    if not timm_name:
        raise ValueError("model.timm_name must be set in config when model.use_timm is true")

    timm_kwargs = {'pretrained': pretrained, 'num_classes': 0, 'in_chans': in_channels}
    patch_size = model_cfg.get('patch_size')
    if patch_size is not None:
        timm_kwargs['patch_size'] = patch_size

    # Instantiate timm backbone without its classifier head (we'll use forward_features)
    try:
        backbone = timm.create_model(timm_name, **timm_kwargs)
    except TypeError as exc:
        if patch_size is not None:
            timm_kwargs.pop('patch_size', None)
            logger.info(
                "timm model '%s' rejected patch_size=%s; retrying with default configuration",
                timm_name,
                patch_size
            )
            try:
                backbone = timm.create_model(timm_name, **timm_kwargs)
            except TypeError:
                raise TypeError(
                    f"timm model '{timm_name}' does not accept patch_size={patch_size}; "
                    "remove model.patch_size from the config or choose a supported value"
                ) from exc
        else:
            raise

    # Determine feature dimension
    embed_dim = getattr(backbone, 'num_features', None)
    if embed_dim is None:
        # try common attribute names
        embed_dim = getattr(backbone, 'feature_info', None)
        if embed_dim is not None:
            # feature_info may be a structure; pick last stage channels
            try:
                embed_dim = backbone.feature_info.info[-1]['num_chs']
            except Exception:
                embed_dim = None
    if embed_dim is None:
        raise RuntimeError(f"Could not infer feature dimension from timm model {timm_name}")

    class TimmWrapper(nn.Module):
        def __init__(self, backbone, embed_dim, num_classes, use_regression, bbox_head_dim, pooling='auto', dropout=0.1):
            super().__init__()
            self.backbone = backbone
            self.embed_dim = embed_dim
            self.num_classes = num_classes
            self.pooling = pooling
            self.use_regression = use_regression
            # Classification head (operates on pooled features)
            self.classification_head = nn.Sequential(
                nn.Linear(embed_dim, max(embed_dim // 2, 32)),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(max(embed_dim // 2, 32), num_classes)
            )
            if use_regression:
                self.regression_head = nn.Sequential(
                    nn.Linear(embed_dim, bbox_head_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(bbox_head_dim, bbox_head_dim // 2),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(bbox_head_dim // 2, 4)
                )

        @staticmethod
        def _decode_center_size(raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            center = torch.sigmoid(raw[:, :2])
            size = torch.sigmoid(raw[:, 2:])
            size = torch.clamp(size, min=1e-3)
            half = size * 0.5
            xmin = torch.clamp(center[:, 0] - half[:, 0], 0.0, 1.0)
            ymin = torch.clamp(center[:, 1] - half[:, 1], 0.0, 1.0)
            xmax = torch.clamp(center[:, 0] + half[:, 0], 0.0, 1.0)
            ymax = torch.clamp(center[:, 1] + half[:, 1], 0.0, 1.0)
            xyxy = torch.stack([xmin, ymin, xmax, ymax], dim=1)
            center_size = torch.cat([center, size], dim=1)
            return xyxy, center_size

        def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
            # Many timm models expose forward_features; prefer that
            if hasattr(self.backbone, 'forward_features'):
                feats = self.backbone.forward_features(x)
            else:
                # fallback to calling model and taking penultimate features if possible
                feats = self.backbone(x)
            outputs = {'attention_weights': None}

            # Spatial feature map -> pool to (B, C)
            if feats.ndim == 4:
                # Some models (e.g., Swin) emit channel-last tensors (B, H, W, C)
                if feats.shape[1] != self.embed_dim and feats.shape[-1] == self.embed_dim:
                    feats = feats.permute(0, 3, 1, 2)
                pooled = F.adaptive_avg_pool2d(feats, 1).squeeze(-1).squeeze(-1)
                classification_logits = self.classification_head(pooled)
                outputs['classification'] = classification_logits
                if self.use_regression:
                    bbox_raw = self.regression_head(pooled)
                    xyxy, center_size = self._decode_center_size(bbox_raw)
                    outputs['regression'] = xyxy
                    outputs['regression_center'] = center_size
                return outputs

            # Token sequence (B, N, C)
            if feats.ndim == 3:
                # decide pooling strategy
                if self.pooling == 'none':
                    # apply heads per-token
                    classification_logits = self.classification_head(feats)
                    outputs['classification'] = classification_logits
                    if self.use_regression:
                        bbox_raw = self.regression_head(feats)
                        xyxy, center_size = self._decode_center_size(bbox_raw)
                        outputs['regression'] = xyxy
                        outputs['regression_center'] = center_size
                    return outputs

                # auto: prefer cls token if present, else mean
                if self.pooling == 'auto':
                    has_cls = False
                    try:
                        state_keys = set(self.backbone.state_dict().keys())
                        has_cls = any('cls_token' in k for k in state_keys) or hasattr(self.backbone, 'cls_token')
                    except Exception:
                        has_cls = hasattr(self.backbone, 'cls_token')
                    if has_cls:
                        pooled = feats[:, 0]
                    else:
                        pooled = feats.mean(dim=1)
                elif self.pooling == 'cls':
                    pooled = feats[:, 0]
                elif self.pooling == 'mean':
                    pooled = feats.mean(dim=1)
                else:
                    # unknown pooling option -> fallback to mean
                    pooled = feats.mean(dim=1)

                classification_logits = self.classification_head(pooled)
                outputs['classification'] = classification_logits
                if self.use_regression:
                    bbox_raw = self.regression_head(pooled)
                    xyxy, center_size = self._decode_center_size(bbox_raw)
                    outputs['regression'] = xyxy
                    outputs['regression_center'] = center_size
                return outputs

            # Fallback: treat as vector
            classification_logits = self.classification_head(feats)
            outputs['classification'] = classification_logits
            if self.use_regression:
                bbox_raw = self.regression_head(feats)
                xyxy, center_size = self._decode_center_size(bbox_raw)
                outputs['regression'] = xyxy
                outputs['regression_center'] = center_size
            return outputs

    wrapper = TimmWrapper(
        backbone,
        embed_dim,
        num_classes,
        use_regression,
        bbox_head_dim,
        pooling=str(model_cfg.get('pooling', 'auto')),
        dropout=float(model_cfg.get('dropout', 0.1)),
    )
    return wrapper


def create_model(config: Dict) -> Tuple[nn.Module, OIII_ViT_Loss]:
    model_cfg = config.get('model', {})
    training_cfg = config.get('training', {})
    preprocess_cfg = config.get('preprocessing', {})

    img_size = int(model_cfg.get('image_size', preprocess_cfg.get('patch_size', 224)))
    patch_size = int(model_cfg.get('patch_size', 16))
    in_channels = int(model_cfg.get('in_channels', 3))
    # Determine number of classes; allow override via data.label_map
    num_classes_cfg = model_cfg.get('num_classes', 3)
    try:
        num_classes = int(num_classes_cfg)
    except Exception:
        num_classes = 3
    label_map_cfg = (config.get('data', {}).get('label_map') or None)
    if label_map_cfg and isinstance(label_map_cfg, dict) and len(label_map_cfg) > 0:
        try:
            mapped_values = [int(v) for v in label_map_cfg.values()]
            inferred_classes = 1 + max(mapped_values)
            if inferred_classes != num_classes:
                logger.info(f"Overriding num_classes from config ({num_classes}) to inferred from label_map ({inferred_classes})")
                num_classes = inferred_classes
        except Exception:
            pass
    embed_dim = int(model_cfg.get('embed_dim', 768))
    depth = int(model_cfg.get('depth', 12))
    num_heads = int(model_cfg.get('num_heads', 12))
    mlp_ratio = float(model_cfg.get('mlp_ratio', 4.0))
    dropout = float(model_cfg.get('dropout', 0.1))
    attention_dropout = float(model_cfg.get('attention_dropout', 0.1))
    use_regression = bool(model_cfg.get('use_regression', True))
    bbox_head_dim = int(model_cfg.get('bbox_head_dim', 128))

    class_weights = training_cfg.get('class_weights')
    if class_weights is not None:
        class_weights = [float(w) for w in class_weights]

    use_timm = bool(model_cfg.get('use_timm', False))
    if use_timm:
        pooling = str(model_cfg.get('pooling', 'auto'))
        model = _build_timm_wrapper(model_cfg, in_channels, num_classes, use_regression, bbox_head_dim, pooling=pooling)
    else:
        model = OIII_ViT(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            num_classes=num_classes,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attention_dropout=attention_dropout,
            use_regression=use_regression,
            bbox_head_dim=bbox_head_dim
        )

    loss_fn = OIII_ViT_Loss(
        classification_weight=float(training_cfg.get('classification_weight', 1.0)),
        bbox_weight=float(training_cfg.get('bbox_weight', 0.5)),
        iou_weight=float(training_cfg.get('iou_weight', 0.0)),
        use_focal_loss=bool(training_cfg.get('use_focal_loss', False)),
        focal_alpha=training_cfg.get('focal_alpha', 0.25),
        focal_gamma=float(training_cfg.get('focal_gamma', 2.0)),
        class_weights=class_weights
    )
    logger.info(f"Model num_classes = {getattr(model, 'num_classes', num_classes)}")

    pretrained_path = training_cfg.get('pretrained_weights') if training_cfg else None
    if pretrained_path:
        ckpt_path = Path(str(pretrained_path)).expanduser()
        if not ckpt_path.is_absolute():
            ckpt_path = (Path.cwd() / ckpt_path).resolve()
        if ckpt_path.is_file():
            logger.info("Loading pretrained weights from %s", ckpt_path)
            checkpoint = torch.load(ckpt_path, map_location='cpu')
            state_dict = checkpoint.get('model_state_dict', checkpoint)
            load_result = model.load_state_dict(state_dict, strict=False)
            missing = list(load_result.missing_keys)
            unexpected = list(load_result.unexpected_keys)
            if missing:
                logger.info("Missing keys while loading pretrained weights: %s", missing)
            if unexpected:
                logger.info("Unexpected keys while loading pretrained weights: %s", unexpected)
        else:
            logger.warning("Pretrained weights path does not exist: %s", ckpt_path)

    return model, loss_fn
