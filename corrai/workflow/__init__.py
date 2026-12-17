"""The measurement loop: survey → plan → (simulated) measurement → register → validate.

``simulate`` reproduces the measurements of a plan from the existing data: each
recommended box is cut out of the existing AFM / FIRE / EDS map at the stage
position and registered to the survey frame like a new measurement.
"""
from .simulate import (ACTION_SOURCE, SimulatedStep, aim_box, alignment_steps, crop_channel, crop_window,
                       is_confident, is_shared_frame, learned_correction, shared_frame_keys, simulate_step,
                       source_group)

__all__ = ["ACTION_SOURCE", "SimulatedStep", "aim_box", "alignment_steps", "crop_channel", "crop_window",
           "is_confident", "is_shared_frame", "learned_correction", "shared_frame_keys", "simulate_step",
           "source_group"]
from .instrument import Acquisition, Instrument, NotAvailable, ReplayInstrument  # noqa: E402

__all__ += ["Acquisition", "Instrument", "NotAvailable", "ReplayInstrument"]
