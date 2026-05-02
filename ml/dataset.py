"""
Dataset module for Multimodal Hate Speech Detection.
Handles loading and preprocessing of the MAMI (Facebook Hateful Memes) dataset.

Label Consolidation Strategy:
    The MAMI dataset has 5 binary labels per meme:
        misogynous, shaming, stereotype, objectification, violence

    We consolidate to 2 labels (binary classification):
        - hate (1): misogynous == 1
        - non_hate (0): misogynous == 0

    This follows the Task A (binary) approach from SemEval-2022 Task 5.
"""

import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from transformers import RobertaTokenizer
import json

from .device_utils import get_thermal_config


# ============================================================
# Label mapping: 5 labels → 2 labels (hate / non-hate)
# ============================================================

ORIGINAL_COLUMNS = [
    'file_name', 'misogynous', 'shaming', 'stereotype',
    'objectification', 'violence'
]

LABEL_MAP = {
    0: 'non_hate',
    1: 'hate'
}

LABEL_MAP_REVERSE = {
    'non_hate': 0,
    'hate': 1
}


def consolidate_labels(df):
    """
    Consolidate the 5 MAMI labels into binary hate/non-hate.

    The 'misogynous' column is the primary indicator:
        - misogynous == 1 → label = 1 (hate)
        - misogynous == 0 → label = 0 (non_hate)

    The other columns (shaming, stereotype, objectification, violence)
    are sub-categories that only apply when misogynous == 1.

    Args:
        df: DataFrame with original MAMI columns

    Returns:
        DataFrame with added 'label' column and 'label_name' column
    """
    df = df.copy()
    df['label'] = df['misogynous'].astype(int)
    df['label_name'] = df['label'].map(LABEL_MAP)

    # Print distribution
    hate_count = (df['label'] == 1).sum()
    non_hate_count = (df['label'] == 0).sum()
    total = len(df)

    print(f"\n📊 Label Distribution (Binary Consolidation):")
    print(f"   ├─ Hate:     {hate_count:>5} ({hate_count/total*100:.1f}%)")
    print(f"   ├─ Non-Hate: {non_hate_count:>5} ({non_hate_count/total*100:.1f}%)")
    print(f"   └─ Total:    {total:>5}")

    # Show original sub-category breakdown for reference
    if 'shaming' in df.columns:
        print(f"\n   Sub-categories (within hate={hate_count}):")
        hate_df = df[df['label'] == 1]
        for col in ['shaming', 'stereotype', 'objectification', 'violence']:
            if col in hate_df.columns:
                count = hate_df[col].sum()
                print(f"     • {col}: {count} ({count/max(hate_count,1)*100:.1f}%)")

    return df


class MAMIDataset(Dataset):
    """
    Dataset class for MAMI (Multimedia Automatic Misogyny Identification) data.

    Labels are consolidated to binary: hate (1) vs non-hate (0).
    Supports BLIP caption enrichment for the proposed model.
    """

    def __init__(self, data_df, image_dir, tokenizer, blip_captions=None,
                 max_text_length=128, image_size=224, transform=None):
        """
        Args:
            data_df: DataFrame with columns ['file_name', 'label', ...]
            image_dir: Path to image directory
            tokenizer: RoBERTa tokenizer instance
            blip_captions: Dict mapping filename -> caption (for enriched model)
            max_text_length: Max token length for text input
            image_size: Image resize dimension
            transform: Custom image transform (if None, uses default)
        """
        self.data = data_df.reset_index(drop=True)
        self.image_dir = image_dir
        self.tokenizer = tokenizer
        self.blip_captions = blip_captions or {}
        self.max_text_length = max_text_length

        # Default image transforms following ImageNet standards
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        filename = str(row['file_name'])

        # Use consolidated binary label
        label = int(row['label'])

        # Load and transform image
        img_path = os.path.join(self.image_dir, filename)
        try:
            image = Image.open(img_path).convert('RGB')
            image = self.transform(image)
        except Exception as e:
            # Return a blank image if loading fails
            print(f"Warning: Could not load image {img_path}: {e}")
            image = torch.zeros(3, 224, 224)

        # Build text input: original text (from OCR) + BLIP caption
        original_text = str(row.get('Text Transcription', ''))
        if original_text == 'nan':
            original_text = ''

        blip_caption = self.blip_captions.get(filename, '')

        if blip_caption:
            enriched_text = f"{original_text} [SEP] Visual context: {blip_caption}"
        else:
            enriched_text = original_text

        # Tokenize text
        encoding = self.tokenizer(
            enriched_text,
            max_length=self.max_text_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'image': image,
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.float32),
            'filename': filename
        }


def load_training_data(training_csv_path):
    """
    Load training data from training.csv (has header + Text Transcription).

    File format (TSV with header):
        file_name  misogynous  shaming  stereotype  objectification  violence  Text Transcription

    Args:
        training_csv_path: Path to training.csv

    Returns:
        DataFrame with consolidated binary labels
    """
    print(f"Loading training data from: {training_csv_path}")
    df = pd.read_csv(training_csv_path, sep='\t', encoding='utf-8')
    df.columns = [c.strip() for c in df.columns]

    print(f"   Loaded {len(df)} training samples with {len(df.columns)} columns")
    print(f"   Columns: {list(df.columns)}")

    # Consolidate to binary labels
    df = consolidate_labels(df)
    return df


def load_test_labels(labels_path):
    """
    Load test labels from test_labels.txt (NO header row).

    File format (TSV without header):
        filename  misogynous  shaming  stereotype  objectification  violence

    Args:
        labels_path: Path to test_labels.txt

    Returns:
        DataFrame with consolidated binary labels
    """
    print(f"Loading test labels from: {labels_path}")
    df = pd.read_csv(
        labels_path, sep='\t', header=None,
        names=['file_name', 'misogynous', 'shaming', 'stereotype',
               'objectification', 'violence']
    )
    print(f"   Loaded {len(df)} test labels")

    # Consolidate to binary labels
    df = consolidate_labels(df)
    return df


def load_test_text(test_csv_path):
    """
    Load test set text transcriptions from Test.csv.

    Args:
        test_csv_path: Path to Test.csv

    Returns:
        DataFrame with file_name and Text Transcription
    """
    print(f"Loading test text from: {test_csv_path}")
    df = pd.read_csv(test_csv_path, sep='\t', encoding='utf-8')
    df.columns = [c.strip() for c in df.columns]
    print(f"   Loaded text for {len(df)} test images")
    return df


def create_data_splits(df, train_ratio=0.85, val_ratio=0.05, seed=42):
    """
    Split dataset into train/val/test sets with stratification on
    the binary label (hate/non-hate).

    Args:
        df: Full DataFrame with consolidated 'label' column
        train_ratio: Proportion for training
        val_ratio: Proportion for validation
        seed: Random seed for reproducibility

    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    from sklearn.model_selection import train_test_split

    # First split: separate test set
    test_ratio = 1.0 - train_ratio - val_ratio
    train_val_df, test_df = train_test_split(
        df, test_size=test_ratio,
        stratify=df['label'],
        random_state=seed
    )

    # Second split: separate validation from training
    val_relative_ratio = val_ratio / (train_ratio + val_ratio)
    train_df, val_df = train_test_split(
        train_val_df, test_size=val_relative_ratio,
        stratify=train_val_df['label'],
        random_state=seed
    )

    print(f"\n📂 Dataset Splits (Binary: Hate vs Non-Hate):")
    for name, split_df in [('Train', train_df), ('Val', val_df), ('Test', test_df)]:
        hate = (split_df['label'] == 1).sum()
        total = len(split_df)
        print(f"   {name:>5}: {total:>5} samples "
              f"(hate: {hate}, non-hate: {total - hate})")

    return train_df, val_df, test_df


def get_dataloaders(train_df, val_df, test_df, image_dir, tokenizer,
                    blip_captions=None, batch_size=16, num_workers=2,
                    pin_memory=True, device=None):
    """
    Create PyTorch DataLoaders for all splits.
    Automatically adjusts settings for Apple Silicon MPS.

    Args:
        train_df, val_df, test_df: DataFrames for each split
        image_dir: Path to image directory
        tokenizer: RoBERTa tokenizer
        blip_captions: Optional dict of BLIP captions
        batch_size: Batch size (will be overridden by thermal config)
        num_workers: Number of data loading workers
        pin_memory: Whether to pin memory (False for MPS)
        device: Torch device (for thermal optimization)

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Get thermal-optimized settings if device is MPS
    if device is not None:
        thermal_cfg = get_thermal_config(device)
        batch_size = thermal_cfg['batch_size']
        num_workers = thermal_cfg['num_workers']
        pin_memory = thermal_cfg['pin_memory']

    # Training augmentation
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    train_dataset = MAMIDataset(
        train_df, image_dir, tokenizer, blip_captions,
        transform=train_transform
    )
    val_dataset = MAMIDataset(
        val_df, image_dir, tokenizer, blip_captions,
        transform=val_test_transform
    )
    test_dataset = MAMIDataset(
        test_df, image_dir, tokenizer, blip_captions,
        transform=val_test_transform
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )

    print(f"\n⚙️  DataLoader Config:")
    print(f"   Batch size: {batch_size}")
    print(f"   Workers: {num_workers}")
    print(f"   Pin memory: {pin_memory}")

    return train_loader, val_loader, test_loader
