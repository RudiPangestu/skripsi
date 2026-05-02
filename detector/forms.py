"""
Django forms for the Hate Speech Detection application.
"""

from django import forms


class ImageUploadForm(forms.Form):
    """Form for uploading an image for hate speech detection."""

    image = forms.ImageField(
        label='Upload Meme Image',
        help_text='Supported formats: JPG, PNG, BMP',
        widget=forms.FileInput(attrs={
            'class': 'form-control',
            'accept': 'image/*',
            'id': 'image-upload'
        })
    )
    text = forms.CharField(
        label='Text from Meme (optional)',
        required=False,
        widget=forms.Textarea(attrs={
            'class': 'form-control',
            'rows': 3,
            'placeholder': 'Enter any text visible in the meme (optional)...',
            'id': 'meme-text'
        })
    )
