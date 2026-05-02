"""
Multimodal Hate Speech Detection Model Architecture.

Two-stage architecture:
- Stage 1: BLIP generates visual context (handled in blip_captioning.py)
- Stage 2: RoBERTa (text) + ResNet-50 (image) fusion model

Also includes a baseline model (without BLIP enrichment) for comparison.
"""

import torch
import torch.nn as nn
from torchvision import models
from transformers import RobertaModel

from .device_utils import get_optimal_device


class MultimodalHateDetector(nn.Module):
    """
    Multimodal fusion model combining RoBERTa for text processing
    and ResNet-50 for image feature extraction.
    
    Architecture:
        Text Branch: RoBERTa → CLS token → 768-dim vector
        Image Branch: ResNet-50 → Global avg pool → 2048-dim vector
        Fusion: Concatenate (2816-dim) → FC layers → Binary classification
    """

    def __init__(self, roberta_model_name='roberta-base',
                 freeze_roberta_layers=8, freeze_resnet_layers=6,
                 dropout_rate=0.3):
        """
        Args:
            roberta_model_name: HuggingFace model name for text encoder
            freeze_roberta_layers: Number of RoBERTa layers to freeze (from bottom)
            freeze_resnet_layers: Number of ResNet layer groups to freeze
            dropout_rate: Dropout rate for regularization
        """
        super(MultimodalHateDetector, self).__init__()

        # ===== Text Branch: RoBERTa =====
        self.roberta = RobertaModel.from_pretrained(roberta_model_name)
        self.text_feature_dim = self.roberta.config.hidden_size  # 768

        # Freeze lower RoBERTa layers for transfer learning
        if freeze_roberta_layers > 0:
            # Freeze embeddings
            for param in self.roberta.embeddings.parameters():
                param.requires_grad = False
            # Freeze specified number of encoder layers
            for i, layer in enumerate(self.roberta.encoder.layer):
                if i < freeze_roberta_layers:
                    for param in layer.parameters():
                        param.requires_grad = False

        # ===== Image Branch: ResNet-50 =====
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        # Remove the final FC layer, keep everything else
        self.resnet_features = nn.Sequential(*list(resnet.children())[:-1])
        self.image_feature_dim = 2048

        # Freeze lower ResNet layers
        resnet_layers = list(self.resnet_features.children())
        if freeze_resnet_layers > 0:
            for i, layer in enumerate(resnet_layers):
                if i < freeze_resnet_layers:
                    for param in layer.parameters():
                        param.requires_grad = False

        # ===== Fusion Classifier =====
        fusion_dim = self.text_feature_dim + self.image_feature_dim  # 768 + 2048 = 2816

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1)
        )

    def forward(self, image, input_ids, attention_mask):
        """
        Forward pass through the multimodal model.
        
        Args:
            image: Batch of images [B, 3, 224, 224]
            input_ids: Tokenized text input IDs [B, max_len]
            attention_mask: Text attention mask [B, max_len]
        
        Returns:
            logits: Raw prediction scores [B, 1]
        """
        # Text branch: Extract CLS token representation
        text_output = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_features = text_output.last_hidden_state[:, 0, :]  # CLS token [B, 768]

        # Image branch: Extract visual features
        image_features = self.resnet_features(image)  # [B, 2048, 1, 1]
        image_features = image_features.squeeze(-1).squeeze(-1)  # [B, 2048]

        # Fusion: Concatenate text and image features
        fused = torch.cat([text_features, image_features], dim=1)  # [B, 2816]

        # Classification
        logits = self.classifier(fused)  # [B, 1]

        return logits

    def get_features(self, image, input_ids, attention_mask):
        """
        Extract feature vectors from both branches (useful for analysis).
        
        Returns:
            Dict with text_features, image_features, fused_features
        """
        with torch.no_grad():
            text_output = self.roberta(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            text_features = text_output.last_hidden_state[:, 0, :]

            image_features = self.resnet_features(image)
            image_features = image_features.squeeze(-1).squeeze(-1)

            fused = torch.cat([text_features, image_features], dim=1)

        return {
            'text_features': text_features,
            'image_features': image_features,
            'fused_features': fused
        }


class BaselineModel(MultimodalHateDetector):
    """
    Baseline model: Same architecture as MultimodalHateDetector
    but designed to be used WITHOUT BLIP caption enrichment.
    
    This serves as the comparison model to demonstrate the value
    of the BLIP context enrichment approach.
    """

    def __init__(self, **kwargs):
        super(BaselineModel, self).__init__(**kwargs)
        # Same architecture, the difference is in the input data:
        # - BaselineModel: receives only original text + image
        # - MultimodalHateDetector: receives BLIP-enriched text + image


def get_model(model_type='proposed', device=None):
    """
    Factory function to create the appropriate model.
    
    Args:
        model_type: 'proposed' (with BLIP) or 'baseline' (without BLIP)
        device: Torch device
    
    Returns:
        Model instance on the specified device
    """
    if device is None:
        device = get_optimal_device()

    if model_type == 'proposed':
        model = MultimodalHateDetector()
    elif model_type == 'baseline':
        model = BaselineModel()
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model = model.to(device)
    print(f"Created {model_type} model on {device}")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    return model
