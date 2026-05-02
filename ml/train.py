"""
Training pipeline for the Multimodal Hate Speech Detection model.

Optimized for Apple Silicon MacBook Pro M5:
- Gradient accumulation to reduce peak GPU load
- Cooldown pauses between epochs to prevent overheating
- MPS cache clearing at regular intervals
- Thermal-aware batch sizing

Trains both the proposed model (with BLIP enrichment) and the baseline
model (without BLIP) for comparative analysis.
"""

import os
import time
import json
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from transformers import RobertaTokenizer
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

from .dataset import (
    load_training_data, load_test_labels, load_test_text,
    create_data_splits, get_dataloaders
)
from .model import get_model
from .blip_captioning import BLIPCaptioner
from .device_utils import (
    get_optimal_device, get_thermal_config,
    clear_gpu_cache, cooldown_pause, print_training_recommendations
)


def train_one_epoch(model, dataloader, criterion, optimizer, device,
                    gradient_accumulation_steps=1, cache_clear_interval=0):
    """
    Train for one epoch with thermal management.

    Args:
        model: The model to train
        dataloader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Torch device
        gradient_accumulation_steps: Accumulate gradients over N steps
        cache_clear_interval: Clear GPU cache every N batches (0=disabled)

    Returns:
        Dict with loss, accuracy, f1, precision, recall
    """
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    total_samples = 0

    optimizer.zero_grad()

    for batch_idx, batch in enumerate(tqdm(dataloader, desc="Training", leave=False)):
        images = batch['image'].to(device)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        logits = model(images, input_ids, attention_mask).squeeze(-1)
        loss = criterion(logits, labels)

        # Scale loss by accumulation steps
        scaled_loss = loss / gradient_accumulation_steps
        scaled_loss.backward()

        # Gradient step after accumulation
        if (batch_idx + 1) % gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * images.size(0)
        total_samples += images.size(0)
        preds = (torch.sigmoid(logits) > 0.5).float()
        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())

        # Periodic GPU cache clearing to reduce thermal pressure
        if cache_clear_interval > 0 and (batch_idx + 1) % cache_clear_interval == 0:
            clear_gpu_cache(device)

    # Final gradient step if there are remaining accumulated gradients
    if (batch_idx + 1) % gradient_accumulation_steps != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()

    avg_loss = total_loss / total_samples
    metrics = compute_metrics(all_labels, all_preds)
    metrics['loss'] = avg_loss

    return metrics


def validate(model, dataloader, criterion, device):
    """
    Validate the model.

    Returns:
        Dict with loss, accuracy, f1, precision, recall
    """
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating", leave=False):
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            logits = model(images, input_ids, attention_mask).squeeze(-1)
            loss = criterion(logits, labels)

            total_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(logits) > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader.dataset)
    metrics = compute_metrics(all_labels, all_preds)
    metrics['loss'] = avg_loss

    # Clear cache after validation
    clear_gpu_cache(device)

    return metrics


def compute_metrics(labels, predictions):
    """Compute classification metrics."""
    return {
        'accuracy': accuracy_score(labels, predictions),
        'precision': precision_score(labels, predictions, zero_division=0),
        'recall': recall_score(labels, predictions, zero_division=0),
        'f1': f1_score(labels, predictions, zero_division=0)
    }


def train_model(
    training_csv_path,
    image_dir,
    save_dir='saved_models',
    model_type='proposed',
    blip_captions_path=None,
    num_epochs=20,
    batch_size=None,
    learning_rate_roberta=2e-5,
    learning_rate_resnet=1e-4,
    patience=5,
    device=None
):
    """
    Full training pipeline with Apple Silicon thermal management.

    Args:
        training_csv_path: Path to training.csv (MAMI format with header)
        image_dir: Path to image directory (TRAINING/)
        save_dir: Directory to save model checkpoints
        model_type: 'proposed' or 'baseline'
        blip_captions_path: Path to BLIP captions JSON (None for baseline)
        num_epochs: Maximum training epochs
        batch_size: Batch size (None = auto-detect from thermal config)
        learning_rate_roberta: Learning rate for RoBERTa parameters
        learning_rate_resnet: Learning rate for ResNet parameters
        patience: Early stopping patience
        device: Torch device (None = auto-detect)

    Returns:
        Dict with training history and best metrics
    """
    # ===== Device & Thermal Setup =====
    if device is None:
        device = get_optimal_device()

    thermal_cfg = get_thermal_config(device)
    print_training_recommendations(device)

    if batch_size is None:
        batch_size = thermal_cfg['batch_size']

    grad_accum = thermal_cfg['gradient_accumulation_steps']
    cooldown_secs = thermal_cfg['cooldown_seconds']
    cache_interval = thermal_cfg['cache_clear_interval']
    effective_batch = batch_size * grad_accum

    print(f"\n🔧 Training Configuration:")
    print(f"   Device: {device}")
    print(f"   Batch size: {batch_size} (effective: {effective_batch} with {grad_accum}x accumulation)")
    print(f"   Cooldown: {cooldown_secs}s between epochs")
    print(f"   Cache clear: every {cache_interval} batches")

    os.makedirs(save_dir, exist_ok=True)

    # ===== Load Data =====
    print("\n📥 Loading dataset...")
    df = load_training_data(training_csv_path)
    train_df, val_df, test_df = create_data_splits(df)

    # Load tokenizer
    tokenizer = RobertaTokenizer.from_pretrained('roberta-base')

    # Load BLIP captions if using proposed model
    blip_captions = None
    if model_type == 'proposed' and blip_captions_path:
        blip_captions = BLIPCaptioner.load_captions(blip_captions_path)
        print(f"   Loaded {len(blip_captions)} BLIP captions")

    # Create data loaders (thermal-aware)
    train_loader, val_loader, test_loader = get_dataloaders(
        train_df, val_df, test_df, image_dir, tokenizer,
        blip_captions=blip_captions, batch_size=batch_size,
        device=device
    )

    # ===== Create Model =====
    model = get_model(model_type, device)

    # Optimizer with differential learning rates
    roberta_params = list(model.roberta.parameters())
    resnet_params = list(model.resnet_features.parameters())
    classifier_params = list(model.classifier.parameters())

    optimizer = AdamW([
        {'params': [p for p in roberta_params if p.requires_grad],
         'lr': learning_rate_roberta},
        {'params': [p for p in resnet_params if p.requires_grad],
         'lr': learning_rate_resnet},
        {'params': classifier_params, 'lr': learning_rate_resnet}
    ], weight_decay=0.01)

    # Learning rate scheduler
    scheduler = ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2, verbose=True
    )

    # Loss function
    criterion = nn.BCEWithLogitsLoss()

    # ===== Training Loop =====
    history = {
        'train_loss': [], 'train_f1': [], 'train_acc': [],
        'val_loss': [], 'val_f1': [], 'val_acc': []
    }

    best_val_f1 = 0
    epochs_without_improvement = 0
    best_model_path = os.path.join(save_dir, f'best_{model_type}_model.pth')

    print(f"\n🚀 Starting training ({model_type} model)...")
    print("=" * 60)

    for epoch in range(num_epochs):
        start_time = time.time()

        # Train with gradient accumulation & cache management
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            gradient_accumulation_steps=grad_accum,
            cache_clear_interval=cache_interval
        )

        # Validate
        val_metrics = validate(model, val_loader, criterion, device)

        # Update scheduler
        scheduler.step(val_metrics['f1'])

        # Record history
        history['train_loss'].append(train_metrics['loss'])
        history['train_f1'].append(train_metrics['f1'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_f1'].append(val_metrics['f1'])
        history['val_acc'].append(val_metrics['accuracy'])

        elapsed = time.time() - start_time

        print(f"\nEpoch {epoch + 1}/{num_epochs} ({elapsed:.1f}s)")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, "
              f"Acc: {train_metrics['accuracy']:.4f}, "
              f"F1: {train_metrics['f1']:.4f}")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
              f"Acc: {val_metrics['accuracy']:.4f}, "
              f"F1: {val_metrics['f1']:.4f}, "
              f"P: {val_metrics['precision']:.4f}, "
              f"R: {val_metrics['recall']:.4f}")

        # Save best model
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': best_val_f1,
                'val_metrics': val_metrics,
                'model_type': model_type
            }, best_model_path)
            print(f"  ★ New best model saved (F1: {best_val_f1:.4f})")
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            print(f"  No improvement for {epochs_without_improvement} epochs")

        # Early stopping
        if epochs_without_improvement >= patience:
            print(f"\nEarly stopping after {epoch + 1} epochs")
            break

        # ❄️ Thermal cooldown between epochs
        cooldown_pause(cooldown_secs, epoch + 1)

    # Save training history
    history_path = os.path.join(save_dir, f'{model_type}_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)

    # Plot training curves
    plot_training_history(history, save_dir, model_type)

    # Final cache cleanup
    clear_gpu_cache(device)

    print(f"\n✅ Training complete. Best validation F1: {best_val_f1:.4f}")
    return history, best_val_f1


def plot_training_history(history, save_dir, model_type):
    """Plot and save training curves."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss
    axes[0].plot(history['train_loss'], label='Train', color='#FF6B6B')
    axes[0].plot(history['val_loss'], label='Validation', color='#4ECDC4')
    axes[0].set_title('Loss', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(history['train_acc'], label='Train', color='#FF6B6B')
    axes[1].plot(history['val_acc'], label='Validation', color='#4ECDC4')
    axes[1].set_title('Accuracy', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # F1 Score
    axes[2].plot(history['train_f1'], label='Train', color='#FF6B6B')
    axes[2].plot(history['val_f1'], label='Validation', color='#4ECDC4')
    axes[2].set_title('F1 Score', fontsize=14, fontweight='bold')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('F1 Score')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.suptitle(f'Training History - {model_type.title()} Model',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{model_type}_training_curves.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Training curves saved to {save_dir}/{model_type}_training_curves.png")
