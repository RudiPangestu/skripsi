"""
Evaluation module for comparing proposed model vs baseline.
Generates comprehensive metrics, confusion matrices, and error analysis.
"""

import os
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from tqdm import tqdm


def evaluate_model(model, dataloader, device):
    """
    Evaluate a model on a dataset.
    
    Returns:
        Dict with predictions, labels, probabilities, filenames
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    all_filenames = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label']
            filenames = batch['filename']

            logits = model(images, input_ids, attention_mask).squeeze(-1)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
            all_filenames.extend(filenames)

    return {
        'predictions': np.array(all_preds),
        'labels': np.array(all_labels),
        'probabilities': np.array(all_probs),
        'filenames': all_filenames
    }


def compute_full_metrics(results):
    """
    Compute comprehensive evaluation metrics.
    
    Returns:
        Dict with all metrics
    """
    labels = results['labels']
    preds = results['predictions']
    probs = results['probabilities']

    metrics = {
        'accuracy': float(accuracy_score(labels, preds)),
        'precision': float(precision_score(labels, preds, zero_division=0)),
        'recall': float(recall_score(labels, preds, zero_division=0)),
        'f1_score': float(f1_score(labels, preds, zero_division=0)),
        'auc_roc': float(roc_auc_score(labels, probs)) if len(np.unique(labels)) > 1 else 0.0,
        'total_samples': len(labels),
        'positive_samples': int(labels.sum()),
        'negative_samples': int(len(labels) - labels.sum()),
        'true_positives': int(((preds == 1) & (labels == 1)).sum()),
        'true_negatives': int(((preds == 0) & (labels == 0)).sum()),
        'false_positives': int(((preds == 1) & (labels == 0)).sum()),
        'false_negatives': int(((preds == 0) & (labels == 1)).sum()),
    }

    return metrics


def compare_models(proposed_results, baseline_results, save_dir='saved_models'):
    """
    Compare proposed (BLIP-enriched) model with baseline model.
    
    Args:
        proposed_results: Results dict from proposed model
        baseline_results: Results dict from baseline model
        save_dir: Directory to save comparison outputs
    """
    os.makedirs(save_dir, exist_ok=True)

    proposed_metrics = compute_full_metrics(proposed_results)
    baseline_metrics = compute_full_metrics(baseline_results)

    # Print comparison table
    print("\n" + "=" * 70)
    print("MODEL COMPARISON: Proposed (BLIP + RoBERTa + ResNet-50) vs Baseline")
    print("=" * 70)
    print(f"{'Metric':<20} {'Proposed':>12} {'Baseline':>12} {'Improvement':>12}")
    print("-" * 56)

    for metric in ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc']:
        proposed_val = proposed_metrics[metric]
        baseline_val = baseline_metrics[metric]
        improvement = proposed_val - baseline_val
        sign = '+' if improvement >= 0 else ''
        print(f"{metric:<20} {proposed_val:>12.4f} {baseline_val:>12.4f} "
              f"{sign}{improvement:>11.4f}")

    print("=" * 70)

    # Save comparison
    comparison = {
        'proposed': proposed_metrics,
        'baseline': baseline_metrics,
        'improvements': {
            metric: proposed_metrics[metric] - baseline_metrics[metric]
            for metric in ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc']
        }
    }
    with open(os.path.join(save_dir, 'model_comparison.json'), 'w') as f:
        json.dump(comparison, f, indent=2)

    # Plot comparison
    plot_comparison(proposed_metrics, baseline_metrics, save_dir)
    plot_confusion_matrices(proposed_results, baseline_results, save_dir)
    plot_roc_curves(proposed_results, baseline_results, save_dir)

    # Error analysis
    error_analysis(proposed_results, baseline_results, save_dir)

    return comparison


def plot_comparison(proposed_metrics, baseline_metrics, save_dir):
    """Plot bar chart comparing model metrics."""
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    proposed_vals = [proposed_metrics[m] for m in metrics]
    baseline_vals = [baseline_metrics[m] for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, proposed_vals, width, label='Proposed (BLIP)',
                   color='#4ECDC4', edgecolor='white')
    bars2 = ax.bar(x + width / 2, baseline_vals, width, label='Baseline',
                   color='#FF6B6B', edgecolor='white')

    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics], fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1)
    ax.grid(axis='y', alpha=0.3)

    # Add value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.01,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.01,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'model_comparison.png'), dpi=150)
    plt.close()


def plot_confusion_matrices(proposed_results, baseline_results, save_dir):
    """Plot confusion matrices for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, results, title in [
        (axes[0], proposed_results, 'Proposed Model (BLIP)'),
        (axes[1], baseline_results, 'Baseline Model')
    ]:
        cm = confusion_matrix(results['labels'], results['predictions'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Non-Hate', 'Hate'],
                    yticklabels=['Non-Hate', 'Hate'])
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')

    plt.suptitle('Confusion Matrices', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrices.png'), dpi=150)
    plt.close()


def plot_roc_curves(proposed_results, baseline_results, save_dir):
    """Plot ROC curves for both models."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for results, label, color in [
        (proposed_results, 'Proposed (BLIP)', '#4ECDC4'),
        (baseline_results, 'Baseline', '#FF6B6B')
    ]:
        fpr, tpr, _ = roc_curve(results['labels'], results['probabilities'])
        auc = roc_auc_score(results['labels'], results['probabilities'])
        ax.plot(fpr, tpr, label=f'{label} (AUC={auc:.4f})', color=color, linewidth=2)

    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'roc_curves.png'), dpi=150)
    plt.close()


def error_analysis(proposed_results, baseline_results, save_dir):
    """
    Analyze cases where the proposed model succeeds but baseline fails.
    This demonstrates the value of BLIP context enrichment.
    """
    proposed_correct = (proposed_results['predictions'] == proposed_results['labels'])
    baseline_correct = (baseline_results['predictions'] == baseline_results['labels'])

    # Cases where proposed succeeds and baseline fails
    proposed_wins = proposed_correct & ~baseline_correct
    # Cases where baseline succeeds and proposed fails
    baseline_wins = ~proposed_correct & baseline_correct
    # Cases where both fail
    both_fail = ~proposed_correct & ~baseline_correct

    analysis = {
        'proposed_wins': int(proposed_wins.sum()),
        'baseline_wins': int(baseline_wins.sum()),
        'both_correct': int((proposed_correct & baseline_correct).sum()),
        'both_fail': int(both_fail.sum()),
        'total_samples': len(proposed_results['labels']),
        'proposed_win_files': [
            proposed_results['filenames'][i]
            for i in range(len(proposed_wins)) if proposed_wins[i]
        ][:20],
        'baseline_win_files': [
            baseline_results['filenames'][i]
            for i in range(len(baseline_wins)) if baseline_wins[i]
        ][:20]
    }

    print(f"\n📊 Error Analysis:")
    print(f"  Proposed wins (BLIP helps): {analysis['proposed_wins']} samples")
    print(f"  Baseline wins: {analysis['baseline_wins']} samples")
    print(f"  Both correct: {analysis['both_correct']} samples")
    print(f"  Both fail: {analysis['both_fail']} samples")

    with open(os.path.join(save_dir, 'error_analysis.json'), 'w') as f:
        json.dump(analysis, f, indent=2)

    return analysis
