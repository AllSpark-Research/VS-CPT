"""Reuse deterministic image-encoder output for one fixed sample and model."""
from contextlib import contextmanager


@contextmanager
def cached_visual_features(backbone, sample_cache, enabled):
    if not enabled:
        yield
        return
    original=backbone.get_image_features
    def cached(*args,**kwargs):
        if 'image_features' not in sample_cache:
            sample_cache['image_features']=original(*args,**kwargs)
        return sample_cache['image_features']
    backbone.get_image_features=cached
    try:
        yield
    finally:
        backbone.get_image_features=original
