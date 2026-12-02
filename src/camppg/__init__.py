"""camppg: beat times and HRV from smartphone-camera fingertip PPG.

The package turns per-frame colour-channel means with frame timestamps into
beat times, RR intervals, HRV metrics and a signal-quality verdict. Every
function takes plain arrays, so the same code serves CSV exports (Welltory
dataset) and series extracted from video files.

Main entry point: :func:`analyze_rgb` with a :class:`PipelineConfig`. The
module docstring of :mod:`camppg.pipeline` lists the processing steps.
Agreement with a reference RR series is handled by :mod:`camppg.align` and
:mod:`camppg.compare`.
"""
from .preprocess import (sort_frames, sanitize_series, dejitter_timestamps,
                         timestamp_diagnostics, find_gaps, resample_uniform,
                         bandpass, prepare_channel)
from .quality import spectral_snr_db, autocorr_sqi, clipping_fraction
from .beats import detect_beats
from .hrv import clean_rr, hrv_metrics
from .pipeline import (PipelineConfig, CameraPPGResult, analyze_rgb, analyze_channel,
                       first_seconds)
from .align import align_to_reference, AlignmentResult
from .compare import (reference_beat_times, nominal_reference_window,
                      aligned_reference_window, matched_intervals, matched_hrv,
                      reference_metrics, agreement, bootstrap_ci)
from .io import load_welltory_recording, list_welltory_recordings

__all__ = [
    "sort_frames", "sanitize_series", "dejitter_timestamps", "timestamp_diagnostics",
    "find_gaps", "resample_uniform", "bandpass", "prepare_channel",
    "spectral_snr_db", "autocorr_sqi", "clipping_fraction", "detect_beats",
    "clean_rr", "hrv_metrics", "PipelineConfig", "CameraPPGResult", "analyze_rgb",
    "analyze_channel", "first_seconds", "align_to_reference", "AlignmentResult",
    "reference_beat_times", "nominal_reference_window", "aligned_reference_window",
    "matched_intervals", "matched_hrv", "reference_metrics", "agreement",
    "bootstrap_ci", "load_welltory_recording", "list_welltory_recordings",
]
