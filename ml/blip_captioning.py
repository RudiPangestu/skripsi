"""
BLIP Image Captioning module for visual context enrichment.
Stage 1 of the two-stage architecture: generates text descriptions
of meme images to enrich the text input for RoBERTa.
"""

import os
import json
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
from tqdm import tqdm

from .device_utils import get_optimal_device, clear_gpu_cache


class BLIPCaptioner:
    """
    Uses the BLIP (Bootstrapping Language-Image Pre-training) model
    to generate descriptive captions for meme images.
    
    These captions serve as "visual context" that bridges the gap
    between the visual and textual modalities.
    """

    def __init__(self, model_name='Salesforce/blip-image-captioning-base', device=None):
        """
        Initialize BLIP captioner.
        
        Args:
            model_name: HuggingFace model identifier
            device: Torch device (auto-detected if None)
        """
        if device is None:
            self.device = get_optimal_device()
        else:
            self.device = device

        print(f"Loading BLIP model on {self.device}...")
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        print("BLIP model loaded successfully.")

    def generate_caption(self, image_path, max_length=50):
        """
        Generate a text caption for a single image.
        
        Args:
            image_path: Path to the image file
            max_length: Maximum caption length in tokens
        
        Returns:
            Generated caption string
        """
        try:
            image = Image.open(image_path).convert('RGB')
            inputs = self.processor(image, return_tensors="pt").to(self.device)

            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    num_beams=4,
                    early_stopping=True
                )

            caption = self.processor.decode(output[0], skip_special_tokens=True)
            return caption
        except Exception as e:
            print(f"Error generating caption for {image_path}: {e}")
            return ""

    def generate_captions_batch(self, image_dir, output_path=None, batch_size=8):
        """
        Generate captions for all images in a directory.
        
        Args:
            image_dir: Directory containing images
            output_path: Path to save captions JSON (optional)
            batch_size: Number of images to process at once
        
        Returns:
            Dict mapping filename -> caption
        """
        captions = {}

        # Get all image files
        image_files = sorted([
            f for f in os.listdir(image_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        ])

        print(f"Generating BLIP captions for {len(image_files)} images...")

        for i in tqdm(range(0, len(image_files), batch_size), desc="BLIP Captioning"):
            batch_files = image_files[i:i + batch_size]
            batch_images = []

            for filename in batch_files:
                img_path = os.path.join(image_dir, filename)
                try:
                    img = Image.open(img_path).convert('RGB')
                    batch_images.append((filename, img))
                except Exception as e:
                    print(f"Skipping {filename}: {e}")
                    captions[filename] = ""

            if not batch_images:
                continue

            # Process batch
            filenames, images = zip(*batch_images)
            try:
                inputs = self.processor(
                    images=list(images),
                    return_tensors="pt",
                    padding=True
                ).to(self.device)

                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_length=50,
                        num_beams=4,
                        early_stopping=True
                    )

                for filename, output in zip(filenames, outputs):
                    caption = self.processor.decode(output, skip_special_tokens=True)
                    captions[filename] = caption
            except Exception as e:
                print(f"Batch processing error: {e}")
                # Fallback to individual processing
                for filename, img in batch_images:
                    try:
                        inp = self.processor(img, return_tensors="pt").to(self.device)
                        with torch.no_grad():
                            out = self.model.generate(**inp, max_length=50)
                        captions[filename] = self.processor.decode(
                            out[0], skip_special_tokens=True
                        )
                    except:
                        captions[filename] = ""

        # Save captions to file
        if output_path:
            os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(captions, f, indent=2, ensure_ascii=False)
            print(f"Saved {len(captions)} captions to {output_path}")

        return captions

    @staticmethod
    def load_captions(captions_path):
        """
        Load pre-generated captions from JSON file.
        
        Args:
            captions_path: Path to captions JSON file
        
        Returns:
            Dict mapping filename -> caption
        """
        if os.path.exists(captions_path):
            with open(captions_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
