#!/usr/bin/env python3
"""
Training script for the Multimodal Hate Speech Detection model.

Usage (from project root, with venv activated):
    python3 run_training.py --model proposed
    python3 run_training.py --model baseline
    python3 run_training.py --model both
    python3 run_training.py --blip-only   # Generate BLIP captions only

Thermal management is automatic for Apple Silicon.
"""

import os
import sys
import argparse

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# MPS environment setup (must be before torch import)
os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'


def main():
    parser = argparse.ArgumentParser(
        description='Train Multimodal Hate Speech Detection Model'
    )
    parser.add_argument(
        '--model', type=str, default='proposed',
        choices=['proposed', 'baseline', 'both'],
        help='Which model to train (default: proposed)'
    )
    parser.add_argument(
        '--blip-only', action='store_true',
        help='Only generate BLIP captions, do not train'
    )
    parser.add_argument(
        '--epochs', type=int, default=20,
        help='Max training epochs (default: 20)'
    )
    parser.add_argument(
        '--batch-size', type=int, default=None,
        help='Batch size (default: auto from thermal config)'
    )
    parser.add_argument(
        '--no-cooldown', action='store_true',
        help='Disable thermal cooldown pauses'
    )
    args = parser.parse_args()

    # Dataset paths
    DATASET_DIR = '/Users/rudipangestu/Downloads/skripsi ku/dataset facebook'
    TRAINING_CSV = os.path.join(DATASET_DIR, 'TRAINING', 'training.csv')
    IMAGE_DIR = os.path.join(DATASET_DIR, 'TRAINING')
    SAVE_DIR = os.path.join(PROJECT_ROOT, 'saved_models')
    BLIP_CAPTIONS = os.path.join(SAVE_DIR, 'blip_captions.json')

    os.makedirs(SAVE_DIR, exist_ok=True)

    # ===== Step 1: Generate BLIP Captions =====
    if args.blip_only or args.model in ('proposed', 'both'):
        if not os.path.exists(BLIP_CAPTIONS):
            print("\n" + "=" * 60)
            print("📸 STEP 1: Generating BLIP Captions")
            print("=" * 60)
            print("This is a one-time process. Captions will be cached.\n")

            from ml.blip_captioning import BLIPCaptioner

            captioner = BLIPCaptioner()
            captioner.generate_captions_batch(
                IMAGE_DIR,
                output_path=BLIP_CAPTIONS,
                batch_size=4  # Small batch for thermal safety
            )
            print(f"\n✅ Captions saved to {BLIP_CAPTIONS}")

            if args.blip_only:
                print("BLIP caption generation complete. Exiting.")
                return
        else:
            print(f"\n✅ BLIP captions already exist: {BLIP_CAPTIONS}")
            if args.blip_only:
                print("Nothing to do. Exiting.")
                return

    # ===== Step 2: Train Model(s) =====
    from ml.train import train_model

    models_to_train = []
    if args.model == 'both':
        models_to_train = ['proposed', 'baseline']
    else:
        models_to_train = [args.model]

    for model_type in models_to_train:
        print("\n" + "=" * 60)
        print(f"🧠 TRAINING: {model_type.upper()} MODEL")
        print("=" * 60)

        blip_path = BLIP_CAPTIONS if model_type == 'proposed' else None

        history, best_f1 = train_model(
            training_csv_path=TRAINING_CSV,
            image_dir=IMAGE_DIR,
            save_dir=SAVE_DIR,
            model_type=model_type,
            blip_captions_path=blip_path,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
        )

        print(f"\n🏆 {model_type.title()} model best F1: {best_f1:.4f}")

    print("\n" + "=" * 60)
    print("✅ All training complete!")
    print(f"   Models saved to: {SAVE_DIR}/")
    print("=" * 60)


if __name__ == '__main__':
    main()
