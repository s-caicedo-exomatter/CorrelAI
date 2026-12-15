"""Affine / similarity refinement with SimpleITK and Mattes mutual information.

Images are passed as working-grid numpy arrays (unit pixel spacing), so the
SimpleITK transform is directly a pixel-space transform. Determinism: regular
(non-random) metric sampling and a single thread.
"""
from __future__ import annotations

import numpy as np
import SimpleITK as sitk


def _img(a: np.ndarray) -> sitk.Image:
    return sitk.GetImageFromArray(np.nan_to_num(np.asarray(a, np.float32)))


def refine_mi(fixed: np.ndarray, moving: np.ndarray, T_init: np.ndarray, kind: str = "affine",
              fixed_mask: np.ndarray | None = None, moving_mask: np.ndarray | None = None,
              bins: int = 32, iterations: int = 200, shrink=(4, 2, 1), smooth=(2.0, 1.0, 0.0)) -> dict:
    """Refine ``T_init`` (moving px → fixed px, 3×3) by maximising Mattes MI.

    ``kind`` is ``"translation"``, ``"similarity"`` or ``"affine"``.
    Returns ``{"T": 3×3 moving→fixed, "metric_init", "metric_final", "stop"}``
    (SimpleITK MI metric values are negative; lower is better).
    """
    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)
    F, M = _img(fixed), _img(moving)
    # SimpleITK transforms map FIXED points -> MOVING points, so invert ours.
    Tinv = np.linalg.inv(T_init)
    A, t = Tinv[:2, :2], Tinv[:2, 2]
    center = np.array([fixed.shape[1] / 2.0, fixed.shape[0] / 2.0])
    if kind == "translation":
        tr = sitk.TranslationTransform(2, (A @ center + t - center).tolist())
    elif kind == "similarity":
        tr = sitk.Similarity2DTransform()
        tr.SetCenter(center.tolist())
        s = float(np.sqrt(abs(np.linalg.det(A))))
        tr.SetScale(s)
        tr.SetAngle(float(np.arctan2(A[1, 0], A[0, 0])))
        tr.SetTranslation((A @ center + t - center).tolist())
    else:
        tr = sitk.AffineTransform(2)
        tr.SetCenter(center.tolist())
        tr.SetMatrix(A.ravel().tolist())
        tr.SetTranslation((A @ center + t - center).tolist())

    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=bins)
    R.SetMetricSamplingStrategy(R.NONE)
    if fixed_mask is not None:
        R.SetMetricFixedMask(sitk.GetImageFromArray(fixed_mask.astype(np.uint8)))
    if moving_mask is not None:
        R.SetMetricMovingMask(sitk.GetImageFromArray(moving_mask.astype(np.uint8)))
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4,
                                               numberOfIterations=iterations, relaxationFactor=0.6)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel(list(shrink))
    R.SetSmoothingSigmasPerLevel(list(smooth))
    R.SetInitialTransform(tr, inPlace=False)
    out = R.Execute(F, M)
    # Evaluate both transforms at full resolution with the same metric.
    E = sitk.ImageRegistrationMethod()
    E.SetMetricAsMattesMutualInformation(numberOfHistogramBins=bins)
    E.SetMetricSamplingStrategy(E.NONE)
    if fixed_mask is not None:
        E.SetMetricFixedMask(sitk.GetImageFromArray(fixed_mask.astype(np.uint8)))
    E.SetInterpolator(sitk.sitkLinear)
    E.SetInitialTransform(tr)
    metric_init = E.MetricEvaluate(F, M)
    E.SetInitialTransform(out)
    metric_final = E.MetricEvaluate(F, M)

    # Convert back: out maps fixed -> moving; we need moving -> fixed.
    o = out.Downcast()
    if isinstance(o, sitk.CompositeTransform):
        o = o.GetNthTransform(0).Downcast()
    if kind == "translation":
        Af, tf, c = np.eye(2), np.array(o.GetOffset()), np.zeros(2)
    else:
        Af, tf, c = np.array(o.GetMatrix()).reshape(2, 2), np.array(o.GetTranslation()), np.array(o.GetCenter())
    Tf2m = np.eye(3)
    Tf2m[:2, :2] = Af
    Tf2m[:2, 2] = tf + c - Af @ c
    return {"T": np.linalg.inv(Tf2m), "metric_init": float(metric_init), "metric_final": float(metric_final),
            "stop": R.GetOptimizerStopConditionDescription()}
