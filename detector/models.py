"""
Database models for the Hate Speech Detection application.
Stores prediction history and model performance metrics.
"""

from django.db import models


class Prediction(models.Model):
    """Stores each hate speech prediction made through the web interface."""

    image = models.ImageField(upload_to='uploads/')
    input_text = models.TextField(blank=True, default='')
    blip_caption = models.TextField(blank=True, default='')
    enriched_text = models.TextField(blank=True, default='')
    prediction = models.CharField(max_length=50)
    confidence = models.FloatField()
    probability = models.FloatField()
    is_hate = models.BooleanField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.prediction} ({self.confidence}%) - {self.created_at.strftime('%Y-%m-%d %H:%M')}"


class ModelMetrics(models.Model):
    """Stores evaluation metrics for trained models."""

    model_type = models.CharField(max_length=50)  # 'proposed' or 'baseline'
    accuracy = models.FloatField()
    precision = models.FloatField()
    recall = models.FloatField()
    f1_score = models.FloatField()
    auc_roc = models.FloatField(null=True, blank=True)
    total_samples = models.IntegerField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']
        verbose_name_plural = 'Model metrics'

    def __str__(self):
        return f"{self.model_type} - F1: {self.f1_score:.4f} ({self.created_at.strftime('%Y-%m-%d')})"
