"""
Inference module for the Multimodal Hate Speech Detection system.
Used by the Django web application to make predictions on new images.
"""

import os
import torch
from PIL import Image
from torchvision import transforms
from transformers import RobertaTokenizer

from .model import MultimodalHateDetector
from .blip_captioning import BLIPCaptioner
from .device_utils import get_optimal_device


class HateSpeechPredictor:
    """
    Inference service for hate speech detection.
    Loads a trained model and provides prediction functionality.
    """

    def __init__(self, model_path, device=None):
        """
        Initialize the predictor with a trained model.
        
        Args:
            model_path: Path to saved model checkpoint (.pth)
            device: Torch device (auto-detected if None)
        """
        if device is None:
            self.device = get_optimal_device()
        else:
            self.device = device

        print(f"Loading model on {self.device}...")

        # Load tokenizer
        self.tokenizer = RobertaTokenizer.from_pretrained('roberta-base')

        # Load model
        self.model = MultimodalHateDetector()

        if os.path.exists(model_path):
            # Always load to CPU first to avoid MPS alignment errors
            # when loading CUDA-trained models
            checkpoint = torch.load(model_path, map_location='cpu')
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded model from epoch {checkpoint.get('epoch', 'unknown')}")
            print(f"Validation F1: {checkpoint.get('val_f1', 'unknown')}")
        else:
            print(f"Warning: No checkpoint found at {model_path}. Using untrained model.")

        self.model.to(self.device)
        self.model.eval()

        # Image transform
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # BLIP captioner (lazy loaded)
        self._blip_captioner = None
        # OCR reader (lazy loaded)
        self._ocr_reader = None

    @property
    def blip_captioner(self):
        """Lazy-load BLIP captioner on first use."""
        if self._blip_captioner is None:
            self._blip_captioner = BLIPCaptioner(device=self.device)
        return self._blip_captioner

    @property
    def ocr_reader(self):
        """Lazy-load EasyOCR reader on first use."""
        if self._ocr_reader is None:
            import easyocr
            self._ocr_reader = easyocr.Reader(['en'], gpu=self.device.type != 'cpu')
            print("EasyOCR reader loaded.")
        return self._ocr_reader

    def extract_text_from_image(self, image_path):
        """
        Extract text from meme image using enhanced OCR.

        Uses multiple preprocessing strategies to maximize text detection
        on memes with stylized fonts (Impact, bold overlays, etc.):
        1. Original image (baseline)
        2. Upscaled + high contrast + sharpened
        3. Grayscale + binarized (for white-on-dark text)

        Returns the result with the most extracted text.
        """
        import cv2
        import numpy as np

        try:
            img = cv2.imread(image_path)
            if img is None:
                return ''

            results_list = []

            # Strategy 1: Original image
            r1 = self.ocr_reader.readtext(img, detail=0)
            results_list.append(' '.join(r1).strip())

            # Strategy 2: Upscale + contrast + sharpen
            h, w = img.shape[:2]
            if max(h, w) < 800:
                scale = 800 / max(h, w)
                img_up = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            else:
                img_up = img.copy()

            # Boost contrast (CLAHE on L channel)
            lab = cv2.cvtColor(img_up, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            enhanced = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

            # Sharpen
            kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
            enhanced = cv2.filter2D(enhanced, -1, kernel)

            r2 = self.ocr_reader.readtext(enhanced, detail=0)
            results_list.append(' '.join(r2).strip())

            # Strategy 3: Grayscale + binary threshold (for white text on dark bg)
            gray = cv2.cvtColor(img_up, cv2.COLOR_BGR2GRAY)
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            r3 = self.ocr_reader.readtext(binary, detail=0)
            results_list.append(' '.join(r3).strip())

            # Pick the longest result (most text extracted = best)
            best = max(results_list, key=len)
            return self._clean_ocr_text(best)

        except Exception as e:
            print(f"OCR error: {e}")
            return ''

    @staticmethod
    def _clean_ocr_text(text):
        """
        Clean OCR output: remove watermarks, garbage chars, URLs.
        Keeps only meaningful words that RoBERTa can understand.
        """
        import re

        if not text:
            return ''

        # Remove URLs and domains
        text = re.sub(r'https?://\S+', '', text)
        text = re.sub(r'\w+\.\w+\.\w+', '', text)
        text = re.sub(r'\w+\.com\b', '', text)
        text = re.sub(r'\w+\.net\b', '', text)
        text = re.sub(r'\w+\.org\b', '', text)

        # Remove common meme watermark site names (including garbled OCR versions)
        watermarks = [
            'quickmeme', 'qulckmeme', 'imgflip', 'memegenerator',
            'makeameme', 'mematic', 'memedroid', 'ifunny', 'kapwing',
            'imgflp', 'knowyourmeme', 'cheezburger', 'funnyjunk',
            'memecenter', 'memeful', 'livememe', 'trollface',
        ]
        text_lower = text.lower()
        for wm in watermarks:
            if wm in text_lower:
                # Remove the word containing the watermark
                text = re.sub(r'\S*' + re.escape(wm) + r'\S*', '', text, flags=re.IGNORECASE)

        # Split into words and filter
        words = text.split()
        clean_words = []
        for word in words:
            w = word.strip('.,!?;:\'\"()-_~')
            if not w:
                continue
            # Skip very short garbage (1-2 chars that aren't real words)
            if len(w) <= 2 and w.lower() not in ('i', 'a', 'an', 'am', 'is', 'it', 'in', 'on', 'no', 'do', 'my', 'me', 'we', 'he', 'so', 'to', 'or', 'if', 'up', 'be'):
                continue
            # Skip words with too many special chars
            alpha_ratio = sum(c.isalpha() for c in w) / max(len(w), 1)
            if alpha_ratio < 0.7:
                continue
            # Skip words with 4+ consecutive consonants (garbled text)
            if re.search(r'[^aeiouAEIOU\syY]{4,}', w):
                continue
            # Skip abnormally long single words (likely garbled watermarks)
            if len(w) > 15:
                continue
            clean_words.append(w)

        result = ' '.join(clean_words).strip()
        result = re.sub(r'\s+', ' ', result)
        return result

    def predict(self, image_path, text='', use_blip=True):
        """
        Predict whether an image/meme contains hate speech.

        Args:
            image_path: Path to the image file
            text: Optional text (if empty, auto-extracted via OCR)
            use_blip: Whether to generate BLIP caption for enrichment

        Returns:
            Dict with prediction, confidence, blip_caption, ocr_text, details
        """
        # Auto-extract text from image if user didn't provide any
        ocr_text = ''
        if not text.strip():
            ocr_text = self.extract_text_from_image(image_path)
            text = ocr_text
            print(f"OCR extracted: \"{ocr_text[:100]}...\"" if len(ocr_text) > 100 else f"OCR extracted: \"{ocr_text}\"")

        # Load and transform image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # Generate BLIP caption if requested
        blip_caption = ''
        if use_blip:
            blip_caption = self.blip_captioner.generate_caption(image_path)

        # Build enriched text
        if blip_caption:
            enriched_text = f"{text} [SEP] Visual context: {blip_caption}"
        else:
            enriched_text = text

        # Tokenize
        encoding = self.tokenizer(
            enriched_text,
            max_length=128,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)

        # Predict
        with torch.no_grad():
            logits = self.model(image_tensor, input_ids, attention_mask).squeeze(-1)
            probability = torch.sigmoid(logits).item()

        is_hate = probability > 0.5
        confidence = probability if is_hate else (1 - probability)

        return {
            'prediction': 'Hate Speech' if is_hate else 'Non-Hate Speech',
            'is_hate': is_hate,
            'confidence': round(confidence * 100, 2),
            'probability': round(probability, 4),
            'blip_caption': blip_caption,
            'ocr_text': ocr_text,
            'input_text': text,
            'enriched_text': enriched_text
        }


# Singleton predictor instance for Django
_predictor_instance = None


def get_predictor(model_path='saved_models/best_proposed_model.pth'):
    """
    Get or create a singleton predictor instance.
    Used by Django views to avoid reloading the model on every request.
    """
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = HateSpeechPredictor(model_path)
    return _predictor_instance
