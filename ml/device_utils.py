"""
Device & Thermal Management for Apple Silicon (M5 MPS).

Provides centralized GPU detection, thermal throttling strategies,
and memory management specifically optimized for MacBook Pro M5.

Strategies to prevent overheating during training:
1. MPS-optimized batch sizes (smaller than CUDA due to shared memory)
2. Periodic GPU cache clearing to reduce memory pressure
3. Cooldown pauses between epochs to let the SoC cool down
4. Gradient accumulation to simulate large batches with smaller GPU loads
5. Mixed precision where supported to reduce compute intensity
"""

import os
import time
import platform
import subprocess
import torch


def get_optimal_device():
    """
    Detect the best available device with Apple Silicon priority.

    Returns:
        torch.device: 'mps' for Apple Silicon, 'cuda' for NVIDIA, 'cpu' fallback
    """
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device('mps')
        print(f"🍎 Apple Silicon detected — using MPS (Metal Performance Shaders)")
        _print_mac_info()
        return device
    elif torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"🟢 CUDA GPU detected: {torch.cuda.get_device_name(0)}")
        return device
    else:
        print("⚪ No GPU detected — using CPU (training will be slow)")
        return torch.device('cpu')


def _print_mac_info():
    """Print Mac hardware info for debugging."""
    try:
        chip = subprocess.check_output(
            ['sysctl', '-n', 'machdep.cpu.brand_string'],
            stderr=subprocess.DEVNULL
        ).decode().strip()
        mem = subprocess.check_output(
            ['sysctl', '-n', 'hw.memsize'],
            stderr=subprocess.DEVNULL
        ).decode().strip()
        mem_gb = int(mem) / (1024 ** 3)
        print(f"   Chip: {chip}")
        print(f"   Memory: {mem_gb:.0f} GB (unified)")
    except Exception:
        print(f"   System: {platform.processor() or 'Apple Silicon'}")


def get_thermal_config(device):
    """
    Get recommended training configuration based on device to prevent
    overheating on MacBook Pro.

    Returns recommended batch_size, num_workers, and cooldown settings.

    Args:
        device: torch.device

    Returns:
        dict: Configuration parameters
    """
    if device.type == 'mps':
        return {
            # Smaller batch size = less GPU memory pressure = less heat
            'batch_size': 8,
            # MPS doesn't benefit from many workers (shared memory arch)
            'num_workers': 2,
            # Simulate batch_size=16 with 2 accumulation steps
            'gradient_accumulation_steps': 2,
            # Pause between epochs to let the SoC cool down (seconds)
            'cooldown_seconds': 10,
            # Clear MPS cache every N batches to prevent memory buildup
            'cache_clear_interval': 50,
            # Use float32 (MPS float16 support is limited)
            'dtype': torch.float32,
            # Pin memory is not beneficial on MPS (unified memory)
            'pin_memory': False,
            # Enable MPS fallback for unsupported ops
            'mps_fallback': True,
        }
    elif device.type == 'cuda':
        return {
            'batch_size': 16,
            'num_workers': 4,
            'gradient_accumulation_steps': 1,
            'cooldown_seconds': 0,
            'cache_clear_interval': 0,
            'dtype': torch.float16,
            'pin_memory': True,
            'mps_fallback': False,
        }
    else:
        return {
            'batch_size': 4,
            'num_workers': 0,
            'gradient_accumulation_steps': 4,
            'cooldown_seconds': 0,
            'cache_clear_interval': 0,
            'dtype': torch.float32,
            'pin_memory': False,
            'mps_fallback': False,
        }


def clear_gpu_cache(device):
    """
    Clear GPU memory cache to reduce thermal pressure.
    On MPS this releases the Metal command buffer cache.
    """
    if device.type == 'mps':
        torch.mps.empty_cache()
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def cooldown_pause(seconds, epoch=None):
    """
    Pause training to let the MacBook cool down.
    This is the most effective thermal management strategy for laptops.

    Args:
        seconds: How long to pause
        epoch: Current epoch number (for logging)
    """
    if seconds <= 0:
        return

    epoch_str = f" (after epoch {epoch})" if epoch is not None else ""
    print(f"   ❄️  Thermal cooldown: pausing {seconds}s{epoch_str}...")
    time.sleep(seconds)
    print(f"   ✅ Cooldown complete, resuming training")


def get_mac_temperature():
    """
    Attempt to read Mac CPU temperature.
    Returns temperature in Celsius or None if unavailable.

    Note: Requires `sudo powermetrics` or third-party tools.
    For safety, we just return None if not accessible.
    """
    try:
        # This requires admin access, so we just return None
        # Users can install `osx-cpu-temp` via brew for monitoring
        return None
    except Exception:
        return None


def setup_mps_environment():
    """
    Set environment variables for optimal MPS performance on Apple Silicon.
    Call this BEFORE importing torch in your training script.
    """
    # Enable MPS fallback to CPU for unsupported operations
    os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'
    # Reduce memory fragmentation
    os.environ['PYTORCH_MPS_LOW_WATERMARK_RATIO'] = '0.0'


def print_training_recommendations(device):
    """Print helpful recommendations for the user's hardware."""
    if device.type == 'mps':
        print("\n" + "=" * 60)
        print("🍎 APPLE SILICON TRAINING TIPS (MacBook Pro M5)")
        print("=" * 60)
        print("  • Batch size 8 digunakan untuk mengurangi panas")
        print("  • Gradient accumulation 2x → efektif batch 16")
        print("  • Cooldown 10 detik antar epoch untuk pendinginan")
        print("  • GPU cache dibersihkan tiap 50 batch")
        print("  • Pastikan MacBook tidak ditutup (ventilasi)")
        print("  • Gunakan cooling pad jika tersedia")
        print("  • Matikan aplikasi berat lainnya saat training")
        print("  • Colokkan charger (performa lebih baik)")
        print("=" * 60 + "\n")
