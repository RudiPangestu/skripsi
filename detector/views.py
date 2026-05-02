"""
Views for the Hate Speech Detection web application.
"""

import os
import json
from django.shortcuts import render, redirect
from django.conf import settings
from django.core.files.storage import default_storage

from .forms import ImageUploadForm
from .models import Prediction, ModelMetrics


def index(request):
    """Main page with upload form."""
    if request.method == 'POST':
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            image = form.cleaned_data['image']
            text = form.cleaned_data.get('text', '')

            # Save the uploaded image
            filename = default_storage.save(
                f'uploads/{image.name}',
                image
            )
            image_path = os.path.join(settings.MEDIA_ROOT, filename)

            try:
                # Import inference module
                from ml.inference import get_predictor

                # Get prediction
                predictor = get_predictor(settings.BEST_MODEL_PATH)
                result = predictor.predict(image_path, text=text, use_blip=True)

                # Save to database
                prediction = Prediction.objects.create(
                    image=filename,
                    input_text=text,
                    blip_caption=result['blip_caption'],
                    enriched_text=result['enriched_text'],
                    prediction=result['prediction'],
                    confidence=result['confidence'],
                    probability=result['probability'],
                    is_hate=result['is_hate']
                )

                return render(request, 'detector/result.html', {
                    'result': result,
                    'prediction': prediction,
                    'image_url': default_storage.url(filename)
                })

            except Exception as e:
                # If model is not trained yet, show demo result
                demo_result = {
                    'prediction': 'Model Not Trained Yet',
                    'is_hate': False,
                    'confidence': 0,
                    'probability': 0,
                    'blip_caption': 'Model needs to be trained first',
                    'input_text': text,
                    'enriched_text': text,
                    'error': str(e)
                }
                return render(request, 'detector/result.html', {
                    'result': demo_result,
                    'image_url': default_storage.url(filename),
                    'error': str(e)
                })
    else:
        form = ImageUploadForm()

    # Get recent predictions
    recent_predictions = Prediction.objects.all()[:5]

    return render(request, 'detector/index.html', {
        'form': form,
        'recent_predictions': recent_predictions
    })


def dashboard(request):
    """Dashboard showing model performance metrics and statistics."""

    # Load model comparison data if available
    comparison_path = os.path.join(settings.MODEL_DIR, 'model_comparison.json')
    comparison = None
    if os.path.exists(comparison_path):
        with open(comparison_path, 'r') as f:
            comparison = json.load(f)

    # Load training history
    proposed_history_path = os.path.join(settings.MODEL_DIR, 'proposed_history.json')
    baseline_history_path = os.path.join(settings.MODEL_DIR, 'baseline_history.json')

    proposed_history = None
    baseline_history = None

    if os.path.exists(proposed_history_path):
        with open(proposed_history_path, 'r') as f:
            proposed_history = json.load(f)

    if os.path.exists(baseline_history_path):
        with open(baseline_history_path, 'r') as f:
            baseline_history = json.load(f)

    # Get prediction statistics
    total_predictions = Prediction.objects.count()
    hate_predictions = Prediction.objects.filter(is_hate=True).count()
    non_hate_predictions = total_predictions - hate_predictions

    # Check for training curve images
    training_curves = {}
    for model_type in ['proposed', 'baseline']:
        img_path = os.path.join(settings.MODEL_DIR, f'{model_type}_training_curves.png')
        if os.path.exists(img_path):
            training_curves[model_type] = img_path

    context = {
        'comparison': comparison,
        'proposed_history': json.dumps(proposed_history) if proposed_history else None,
        'baseline_history': json.dumps(baseline_history) if baseline_history else None,
        'total_predictions': total_predictions,
        'hate_predictions': hate_predictions,
        'non_hate_predictions': non_hate_predictions,
        'training_curves': training_curves,
    }

    return render(request, 'detector/dashboard.html', context)


def history(request):
    """View prediction history."""
    predictions = Prediction.objects.all()[:50]
    return render(request, 'detector/history.html', {
        'predictions': predictions
    })
