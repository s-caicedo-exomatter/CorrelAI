"""Composition analysis: BSD composition and EDS (maps, spectral cube, spectra).

Builds on :mod:`corrai.loaders` without changing it. Start with::

    from corrai.composition import load_composition, element_maps_from_cube, find_peaks
    comp = load_composition("Data", "brass")["main"]
    maps = element_maps_from_cube(comp.cube, ["Cu", "Zn"])
"""
from .data import CompositionField, Spectrum, load_composition
from .lines import LINES, fwhm_eV, identify, line_energy
from .maps import ElementMap, element_map, element_maps_from_cube, find_peaks, sum_spectrum
from .bsd_contrast import (BSDContrast, BSDObjects, analyse_bsd_contrast, bsd_contrast, classify_objects,
                           object_heights, remove_gradient_crosstalk)

from . import bsd_classifier
from .phases import (PhaseCountResult, PhaseMap, choose_n_phases, masked_smooth, phase_map_by_contrast,
                     relief_mask)

__all__ = ["bsd_classifier", "PhaseMap", "PhaseCountResult", "choose_n_phases", "masked_smooth", "phase_map_by_contrast", "relief_mask", "load_composition", "CompositionField", "Spectrum", "LINES", "line_energy", "fwhm_eV", "identify",
           "ElementMap", "element_map", "element_maps_from_cube", "sum_spectrum", "find_peaks",
           "BSDContrast", "BSDObjects", "bsd_contrast", "classify_objects", "remove_gradient_crosstalk",
           "analyse_bsd_contrast", "object_heights"]
