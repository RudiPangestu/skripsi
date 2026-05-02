"""Admin configuration for the Hate Speech Detection app."""

from django.contrib import admin
from .models import Prediction, ModelMetrics


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ['prediction', 'confidence', 'is_hate', 'created_at']
    list_filter = ['is_hate', 'created_at']
    search_fields = ['input_text', 'blip_caption']
    readonly_fields = ['created_at']


@admin.register(ModelMetrics)
class ModelMetricsAdmin(admin.ModelAdmin):
    list_display = ['model_type', 'accuracy', 'precision', 'recall', 'f1_score', 'created_at']
    list_filter = ['model_type', 'created_at']
