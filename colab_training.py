# %% [markdown]
# # 🛡️ HateGuard AI - Multimodal Hate Speech Detection
# ## Training on Google Colab (GPU)
# **Architecture:** BLIP + RoBERTa + ResNet-50 Fusion
#
# ### Setup Instructions:
# 1. Pastikan file zip ada di Drive: `MyDrive/SKRIPSI/Project/dataset facebook.zip`
# 2. Set Runtime → Change runtime type → **T4 GPU**
# 3. Run semua cell dari atas ke bawah

# %% [markdown]
# ## Cell 1: Install, Mount Drive & Extract Dataset

# %%
!pip install -q torch torchvision transformers scikit-learn pandas matplotlib seaborn tqdm Pillow

from google.colab import drive
drive.mount('/content/drive')

import os, zipfile

# === Paths ===
ZIP_PATH = '/content/drive/MyDrive/SKRIPSI/Project/dataset facebook.zip'
EXTRACT_DIR = '/content/dataset'  # Extract ke disk lokal Colab (lebih cepat dari Drive)
SAVE_DIR = '/content/drive/MyDrive/SKRIPSI/Project/saved_models'  # Simpan model ke Drive
os.makedirs(SAVE_DIR, exist_ok=True)

# === Extract zip (one-time, ~1-2 menit) ===
if not os.path.exists(EXTRACT_DIR):
    assert os.path.exists(ZIP_PATH), f"❌ Zip tidak ditemukan di: {ZIP_PATH}"
    print(f"📦 Extracting dataset from zip...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as z:
        z.extractall(EXTRACT_DIR)
    print(f"✅ Extracted to {EXTRACT_DIR}")
else:
    print(f"✅ Dataset sudah di-extract sebelumnya")

# === Auto-detect folder structure ===
# Zip mungkin extract ke /content/dataset/dataset facebook/ atau langsung
DATASET_DIR = EXTRACT_DIR
for sub in os.listdir(EXTRACT_DIR):
    candidate = os.path.join(EXTRACT_DIR, sub)
    if os.path.isdir(candidate) and os.path.exists(os.path.join(candidate, 'TRAINING')):
        DATASET_DIR = candidate
        break

IMAGE_DIR = os.path.join(DATASET_DIR, 'TRAINING')
TRAINING_CSV = os.path.join(IMAGE_DIR, 'training.csv')
BLIP_CAPTIONS_PATH = os.path.join(SAVE_DIR, 'blip_captions.json')

# Verify
assert os.path.exists(TRAINING_CSV), f"❌ training.csv not found at {TRAINING_CSV}\nContents: {os.listdir(DATASET_DIR)}"
n_imgs = len([f for f in os.listdir(IMAGE_DIR) if f.lower().endswith('.jpg')])
print(f"✅ Dataset: {DATASET_DIR}")
print(f"✅ Training CSV: {TRAINING_CSV}")
print(f"✅ Images: {n_imgs} files")

# %% [markdown]
# ## Cell 2: Dataset Module (Binary Label Consolidation)

# %%
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from transformers import RobertaModel, RobertaTokenizer
from transformers import BlipProcessor, BlipForConditionalGeneration
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score, roc_curve)
from PIL import Image
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import time

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🔧 Device: {device}")
if device.type == 'cuda':
    print(f"   GPU: {torch.cuda.get_device_name(0)}")

LABEL_MAP = {0: 'non_hate', 1: 'hate'}

def load_training_data(csv_path):
    """Load training.csv and consolidate to binary labels."""
    df = pd.read_csv(csv_path, sep='\t', encoding='utf-8')
    df.columns = [c.strip() for c in df.columns]
    df['label'] = df['misogynous'].astype(int)
    df['label_name'] = df['label'].map(LABEL_MAP)

    hate = (df['label'] == 1).sum()
    total = len(df)
    print(f"\n📊 Label Distribution:")
    print(f"   Hate:     {hate:>5} ({hate/total*100:.1f}%)")
    print(f"   Non-Hate: {total-hate:>5} ({(total-hate)/total*100:.1f}%)")
    print(f"   Total:    {total:>5}")
    return df

def create_splits(df, train_r=0.85, val_r=0.05, seed=42):
    test_r = 1.0 - train_r - val_r
    tv, test = train_test_split(df, test_size=test_r, stratify=df['label'], random_state=seed)
    val_rel = val_r / (train_r + val_r)
    train, val = train_test_split(tv, test_size=val_rel, stratify=tv['label'], random_state=seed)
    for n, s in [('Train', train), ('Val', val), ('Test', test)]:
        h = (s['label']==1).sum()
        print(f"   {n:>5}: {len(s)} (hate:{h}, non-hate:{len(s)-h})")
    return train, val, test

class MAMIDataset(Dataset):
    def __init__(self, df, img_dir, tokenizer, captions=None, transform=None, max_len=128):
        self.data = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.tokenizer = tokenizer
        self.captions = captions or {}
        self.max_len = max_len
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        fn = str(row['file_name'])
        label = int(row['label'])

        try:
            img = Image.open(os.path.join(self.img_dir, fn)).convert('RGB')
            img = self.transform(img)
        except:
            img = torch.zeros(3, 224, 224)

        text = str(row.get('Text Transcription', ''))
        if text == 'nan': text = ''
        cap = self.captions.get(fn, '')
        enriched = f"{text} [SEP] Visual context: {cap}" if cap else text

        enc = self.tokenizer(enriched, max_length=self.max_len, padding='max_length',
                             truncation=True, return_tensors='pt')
        return {
            'image': img,
            'input_ids': enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.float32),
            'filename': fn
        }

# Load data
df = load_training_data(TRAINING_CSV)
train_df, val_df, test_df = create_splits(df)
tokenizer = RobertaTokenizer.from_pretrained('roberta-base')

# %% [markdown]
# ## Cell 3: Generate BLIP Captions (Stage 1)

# %%
if os.path.exists(BLIP_CAPTIONS_PATH):
    print(f"✅ BLIP captions already cached, loading...")
    with open(BLIP_CAPTIONS_PATH, 'r') as f:
        blip_captions = json.load(f)
    print(f"   Loaded {len(blip_captions)} captions")
else:
    print("📸 Generating BLIP captions (one-time, ~15-20 min on T4 GPU)...")
    processor = BlipProcessor.from_pretrained('Salesforce/blip-image-captioning-base')
    blip_model = BlipForConditionalGeneration.from_pretrained(
        'Salesforce/blip-image-captioning-base').to(device).eval()

    image_files = sorted([f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.jpg','.png'))])
    blip_captions = {}
    batch_size = 16  # Colab GPU can handle larger batches

    for i in tqdm(range(0, len(image_files), batch_size), desc="BLIP Captioning"):
        batch_files = image_files[i:i+batch_size]
        batch_imgs = []
        batch_names = []
        for fn in batch_files:
            try:
                img = Image.open(os.path.join(IMAGE_DIR, fn)).convert('RGB')
                batch_imgs.append(img)
                batch_names.append(fn)
            except:
                blip_captions[fn] = ""

        if not batch_imgs: continue
        try:
            inputs = processor(images=batch_imgs, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                out = blip_model.generate(**inputs, max_length=50, num_beams=4)
            for fn, o in zip(batch_names, out):
                blip_captions[fn] = processor.decode(o, skip_special_tokens=True)
        except Exception as e:
            for fn, img in zip(batch_names, batch_imgs):
                try:
                    inp = processor(img, return_tensors="pt").to(device)
                    with torch.no_grad():
                        o = blip_model.generate(**inp, max_length=50)
                    blip_captions[fn] = processor.decode(o[0], skip_special_tokens=True)
                except:
                    blip_captions[fn] = ""

    # Save & free memory
    with open(BLIP_CAPTIONS_PATH, 'w') as f:
        json.dump(blip_captions, f, indent=2, ensure_ascii=False)
    del blip_model, processor
    torch.cuda.empty_cache()
    print(f"✅ Saved {len(blip_captions)} captions to Drive")

# Preview some captions
for fn in list(blip_captions.keys())[:3]:
    print(f"  {fn}: \"{blip_captions[fn]}\"")

# %% [markdown]
# ## Cell 4: Model Architecture (RoBERTa + ResNet-50 Fusion)

# %%
class MultimodalHateDetector(nn.Module):
    """RoBERTa (768-dim) + ResNet-50 (2048-dim) → Fusion → Binary Classification"""

    def __init__(self, freeze_roberta=8, freeze_resnet=6, dropout=0.3):
        super().__init__()
        # Text Branch
        self.roberta = RobertaModel.from_pretrained('roberta-base')
        if freeze_roberta > 0:
            for p in self.roberta.embeddings.parameters(): p.requires_grad = False
            for i, layer in enumerate(self.roberta.encoder.layer):
                if i < freeze_roberta:
                    for p in layer.parameters(): p.requires_grad = False

        # Image Branch
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.resnet_features = nn.Sequential(*list(resnet.children())[:-1])
        layers = list(self.resnet_features.children())
        if freeze_resnet > 0:
            for i, layer in enumerate(layers):
                if i < freeze_resnet:
                    for p in layer.parameters(): p.requires_grad = False

        # Fusion Classifier: 768 + 2048 = 2816
        self.classifier = nn.Sequential(
            nn.Linear(2816, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, image, input_ids, attention_mask):
        txt = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        txt_feat = txt.last_hidden_state[:, 0, :]  # CLS [B, 768]
        img_feat = self.resnet_features(image).squeeze(-1).squeeze(-1)  # [B, 2048]
        fused = torch.cat([txt_feat, img_feat], dim=1)  # [B, 2816]
        return self.classifier(fused)

def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total: {total:,} | Trainable: {train:,}")

print("Creating model...")
model = MultimodalHateDetector().to(device)
count_params(model)

# %% [markdown]
# ## Cell 5: Training Function

# %%
def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, preds, labels = 0, [], []
    for batch in tqdm(loader, desc="Train", leave=False):
        imgs = batch['image'].to(device)
        ids = batch['input_ids'].to(device)
        mask = batch['attention_mask'].to(device)
        lbl = batch['label'].to(device)

        optimizer.zero_grad()
        logits = model(imgs, ids, mask).squeeze(-1)
        loss = criterion(logits, lbl)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds.extend((torch.sigmoid(logits) > 0.5).float().cpu().numpy())
        labels.extend(lbl.cpu().numpy())

    n = len(loader.dataset)
    return {
        'loss': total_loss / n,
        'acc': accuracy_score(labels, preds),
        'f1': f1_score(labels, preds, zero_division=0),
        'prec': precision_score(labels, preds, zero_division=0),
        'rec': recall_score(labels, preds, zero_division=0),
    }

@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, preds, labels, probs = 0, [], [], []
    for batch in tqdm(loader, desc="Eval", leave=False):
        imgs = batch['image'].to(device)
        ids = batch['input_ids'].to(device)
        mask = batch['attention_mask'].to(device)
        lbl = batch['label'].to(device)

        logits = model(imgs, ids, mask).squeeze(-1)
        loss = criterion(logits, lbl)

        total_loss += loss.item() * imgs.size(0)
        prob = torch.sigmoid(logits)
        preds.extend((prob > 0.5).float().cpu().numpy())
        probs.extend(prob.cpu().numpy())
        labels.extend(lbl.cpu().numpy())

    n = len(loader.dataset)
    return {
        'loss': total_loss / n,
        'acc': accuracy_score(labels, preds),
        'f1': f1_score(labels, preds, zero_division=0),
        'prec': precision_score(labels, preds, zero_division=0),
        'rec': recall_score(labels, preds, zero_division=0),
        'preds': np.array(preds), 'labels': np.array(labels), 'probs': np.array(probs),
    }

def full_train(model, train_loader, val_loader, model_name, epochs=20, patience=5):
    optimizer = torch.optim.AdamW([
        {'params': [p for p in model.roberta.parameters() if p.requires_grad], 'lr': 2e-5},
        {'params': [p for p in model.resnet_features.parameters() if p.requires_grad], 'lr': 1e-4},
        {'params': model.classifier.parameters(), 'lr': 1e-4},
    ], weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', factor=0.5, patience=2)
    criterion = nn.BCEWithLogitsLoss()
    history = {'train_loss':[], 'train_f1':[], 'val_loss':[], 'val_f1':[], 'val_acc':[]}
    best_f1, no_improve = 0, 0
    save_path = os.path.join(SAVE_DIR, f'best_{model_name}_model.pth')

    for epoch in range(epochs):
        t0 = time.time()
        tm = train_epoch(model, train_loader, criterion, optimizer)
        vm = evaluate(model, val_loader, criterion)
        scheduler.step(vm['f1'])

        history['train_loss'].append(tm['loss']); history['train_f1'].append(tm['f1'])
        history['val_loss'].append(vm['loss']); history['val_f1'].append(vm['f1'])
        history['val_acc'].append(vm['acc'])

        dt = time.time() - t0
        print(f"Epoch {epoch+1}/{epochs} ({dt:.0f}s) | "
              f"Train Loss:{tm['loss']:.4f} F1:{tm['f1']:.4f} | "
              f"Val Loss:{vm['loss']:.4f} F1:{vm['f1']:.4f} Acc:{vm['acc']:.4f}")

        if vm['f1'] > best_f1:
            best_f1 = vm['f1']
            torch.save({'epoch': epoch+1, 'model_state_dict': model.state_dict(),
                        'val_f1': best_f1, 'model_type': model_name}, save_path)
            print(f"  ★ Best model saved (F1: {best_f1:.4f})")
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    with open(os.path.join(SAVE_DIR, f'{model_name}_history.json'), 'w') as f:
        json.dump(history, f)
    return history, best_f1

# %% [markdown]
# ## Cell 6: Train PROPOSED Model (with BLIP)

# %%
print("=" * 60)
print("🚀 TRAINING: PROPOSED MODEL (BLIP + RoBERTa + ResNet-50)")
print("=" * 60)

train_tf = transforms.Compose([
    transforms.Resize((256,256)), transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.1, 0.1),
    transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
val_tf = transforms.Compose([
    transforms.Resize((224,224)), transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

BS = 16
train_loader_p = DataLoader(MAMIDataset(train_df, IMAGE_DIR, tokenizer, blip_captions, train_tf), batch_size=BS, shuffle=True, num_workers=2, pin_memory=True)
val_loader_p = DataLoader(MAMIDataset(val_df, IMAGE_DIR, tokenizer, blip_captions, val_tf), batch_size=BS, num_workers=2, pin_memory=True)
test_loader_p = DataLoader(MAMIDataset(test_df, IMAGE_DIR, tokenizer, blip_captions, val_tf), batch_size=BS, num_workers=2, pin_memory=True)

model_proposed = MultimodalHateDetector().to(device)
hist_p, best_p = full_train(model_proposed, train_loader_p, val_loader_p, 'proposed')
print(f"\n🏆 Proposed Best F1: {best_p:.4f}")

# %% [markdown]
# ## Cell 7: Train BASELINE Model (without BLIP)

# %%
print("=" * 60)
print("🚀 TRAINING: BASELINE MODEL (RoBERTa + ResNet-50, no BLIP)")
print("=" * 60)

train_loader_b = DataLoader(MAMIDataset(train_df, IMAGE_DIR, tokenizer, None, train_tf), batch_size=BS, shuffle=True, num_workers=2, pin_memory=True)
val_loader_b = DataLoader(MAMIDataset(val_df, IMAGE_DIR, tokenizer, None, val_tf), batch_size=BS, num_workers=2, pin_memory=True)
test_loader_b = DataLoader(MAMIDataset(test_df, IMAGE_DIR, tokenizer, None, val_tf), batch_size=BS, num_workers=2, pin_memory=True)

model_baseline = MultimodalHateDetector().to(device)
hist_b, best_b = full_train(model_baseline, train_loader_b, val_loader_b, 'baseline')
print(f"\n🏆 Baseline Best F1: {best_b:.4f}")

# %% [markdown]
# ## Cell 8: Evaluate & Compare Both Models

# %%
print("=" * 60)
print("📊 EVALUATION & COMPARISON")
print("=" * 60)

criterion = nn.BCEWithLogitsLoss()

# Load best proposed model
ckpt_p = torch.load(os.path.join(SAVE_DIR, 'best_proposed_model.pth'), map_location=device)
model_proposed.load_state_dict(ckpt_p['model_state_dict'])
res_p = evaluate(model_proposed, test_loader_p, criterion)

# Load best baseline model
ckpt_b = torch.load(os.path.join(SAVE_DIR, 'best_baseline_model.pth'), map_location=device)
model_baseline.load_state_dict(ckpt_b['model_state_dict'])
res_b = evaluate(model_baseline, test_loader_b, criterion)

# Comparison table
print(f"\n{'Metric':<15} {'Proposed':>10} {'Baseline':>10} {'Δ':>10}")
print("-" * 45)
for m, k in [('Accuracy','acc'),('Precision','prec'),('Recall','rec'),('F1-Score','f1')]:
    d = res_p[k] - res_b[k]
    print(f"{m:<15} {res_p[k]:>10.4f} {res_b[k]:>10.4f} {'+' if d>=0 else ''}{d:>9.4f}")

# Save comparison
comparison = {
    'proposed': {k: float(res_p[k]) for k in ['acc','prec','rec','f1']},
    'baseline': {k: float(res_b[k]) for k in ['acc','prec','rec','f1']},
}
with open(os.path.join(SAVE_DIR, 'model_comparison.json'), 'w') as f:
    json.dump(comparison, f, indent=2)

# %% [markdown]
# ## Cell 9: Visualizations

# %%
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# Training curves - Proposed
axes[0,0].plot(hist_p['train_loss'], label='Train', color='#FF6B6B')
axes[0,0].plot(hist_p['val_loss'], label='Val', color='#4ECDC4')
axes[0,0].set_title('Proposed: Loss'); axes[0,0].legend(); axes[0,0].grid(alpha=0.3)

axes[0,1].plot(hist_p['train_f1'], label='Train', color='#FF6B6B')
axes[0,1].plot(hist_p['val_f1'], label='Val', color='#4ECDC4')
axes[0,1].set_title('Proposed: F1'); axes[0,1].legend(); axes[0,1].grid(alpha=0.3)

# Confusion matrices
for ax, res, title in [(axes[0,2], res_p, 'Proposed'), (axes[1,2], res_b, 'Baseline')]:
    cm = confusion_matrix(res['labels'], res['preds'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Non-Hate','Hate'], yticklabels=['Non-Hate','Hate'])
    ax.set_title(f'{title}: Confusion Matrix'); ax.set_ylabel('Actual'); ax.set_xlabel('Predicted')

# Training curves - Baseline
axes[1,0].plot(hist_b['train_loss'], label='Train', color='#FF6B6B')
axes[1,0].plot(hist_b['val_loss'], label='Val', color='#4ECDC4')
axes[1,0].set_title('Baseline: Loss'); axes[1,0].legend(); axes[1,0].grid(alpha=0.3)

axes[1,1].plot(hist_b['train_f1'], label='Train', color='#FF6B6B')
axes[1,1].plot(hist_b['val_f1'], label='Val', color='#4ECDC4')
axes[1,1].set_title('Baseline: F1'); axes[1,1].legend(); axes[1,1].grid(alpha=0.3)

plt.suptitle('Model Comparison', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, 'comparison_charts.png'), dpi=150)
plt.show()

# ROC Curves
fig, ax = plt.subplots(figsize=(8,6))
for res, name, color in [(res_p,'Proposed','#4ECDC4'),(res_b,'Baseline','#FF6B6B')]:
    fpr, tpr, _ = roc_curve(res['labels'], res['probs'])
    auc = roc_auc_score(res['labels'], res['probs'])
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.4f})', color=color, linewidth=2)
ax.plot([0,1],[0,1],'k--',alpha=0.3)
ax.set_xlabel('FPR'); ax.set_ylabel('TPR'); ax.set_title('ROC Curves')
ax.legend(); ax.grid(alpha=0.3)
plt.savefig(os.path.join(SAVE_DIR, 'roc_curves.png'), dpi=150)
plt.show()

# Bar comparison
fig, ax = plt.subplots(figsize=(10,6))
metrics = ['acc','prec','rec','f1']
x = np.arange(len(metrics)); w = 0.35
b1 = ax.bar(x-w/2, [res_p[m] for m in metrics], w, label='Proposed (BLIP)', color='#4ECDC4')
b2 = ax.bar(x+w/2, [res_b[m] for m in metrics], w, label='Baseline', color='#FF6B6B')
ax.set_xticks(x); ax.set_xticklabels(['Accuracy','Precision','Recall','F1'])
ax.set_ylim(0,1); ax.legend(); ax.set_title('Model Comparison'); ax.grid(axis='y', alpha=0.3)
for bars in [b1,b2]:
    for bar in bars:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
plt.savefig(os.path.join(SAVE_DIR, 'model_comparison.png'), dpi=150)
plt.show()

print(f"\n✅ All charts saved to: {SAVE_DIR}/")
print("📥 Download best_proposed_model.pth ke laptop untuk dipakai di Django app")
