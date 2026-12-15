"""Data loading: JSON sidecars + TIFF/NumPy arrays -> Sample/Field/Channel."""
from .catalog import classify, find_sample_dir, load_sample
from .channel import MODALITIES, Channel, Field, Sample, SpectralCube
from .known_issues import KNOWN_ISSUES
from .schemas import Geometry, normalise_units, parse_geometry

__all__ = ["load_sample", "find_sample_dir", "classify", "Channel", "Field", "Sample",
           "SpectralCube", "MODALITIES", "KNOWN_ISSUES", "Geometry", "parse_geometry",
           "normalise_units"]
