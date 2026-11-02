"""Mel-cepstral distortion (MCD) and log-F0 RMSE between a synthesized clip and its real recording.

Copied from ESPnet's TTS evaluation scripts (Apache-2.0, Copyright 2020-2021 Wen-Chin Huang and
Tomoki Hayashi), commit 24c3676a8d4c2e60d2726e9bcd9bdbed740610e0:
  egs2/TEMPLATE/asr1/pyscripts/utils/evaluate_mcd.py  -> sptk_extract, mcd
  egs2/TEMPLATE/asr1/pyscripts/utils/evaluate_f0.py   -> world_extract, log_f0_rmse
The feature extraction and the arithmetic are unchanged, with ESPnet's command-line defaults (1024-
point FFT, 256-sample shift, F0 range 40-800 Hz, mel-cepstrum order and alpha chosen from the sample
rate). Only the file handling changed: each function takes one pair of waveforms instead of two
folders, and returns NaN instead of crashing when a clip is too short or has no voiced frames in
common with the recording (both can happen with a model that has not learned to speak yet).

Both metrics align the two clips with dynamic time warping (DTW) first, because a synthesized
sentence is never spoken at exactly the same pace as the recording. Lower is better; 0 = identical.
"""

import warnings

import numpy as np
import soundfile as sf
from fastdtw import fastdtw
from scipy import spatial

with warnings.catch_warnings():
    # pysptk and pyworld still import the deprecated pkg_resources (setuptools<81 keeps it working).
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
    import pysptk
    import pyworld as pw

N_FFT = 1024
N_SHIFT = 256
F0_MIN = 40
F0_MAX = 800


def sptk_extract(x, fs, n_fft=512, n_shift=256, mcep_dim=25, mcep_alpha=0.41, is_padding=False):
    """Extract SPTK-based mel-cepstrum, one Hamming-windowed frame at a time -> (N, mcep_dim + 1)."""
    # perform padding
    if is_padding:
        n_pad = n_fft - (len(x) - n_fft) % n_shift
        x = np.pad(x, (0, n_pad), "reflect")

    # get number of frames
    n_frame = (len(x) - n_fft) // n_shift + 1

    # get window function
    win = pysptk.sptk.hamming(n_fft)

    # check mcep and alpha
    if mcep_dim is None or mcep_alpha is None:
        mcep_dim, mcep_alpha = _get_best_mcep_params(fs)

    # calculate spectrogram
    mcep = [
        pysptk.mcep(
            x[n_shift * i : n_shift * i + n_fft] * win,
            mcep_dim,
            mcep_alpha,
            eps=1e-6,
            etype=1,
        )
        for i in range(n_frame)
    ]

    return np.stack(mcep)


def world_extract(x, fs, f0min=40, f0max=800, n_fft=512, n_shift=256, mcep_dim=25, mcep_alpha=0.41):
    """Extract World-based mel-cepstrum (N, mcep_dim + 1) and F0 sequence (N,); F0 = 0 when unvoiced."""
    # extract features
    x = x.astype(np.float64)
    f0, time_axis = pw.harvest(
        x,
        fs,
        f0_floor=f0min,
        f0_ceil=f0max,
        frame_period=n_shift / fs * 1000,
    )
    sp = pw.cheaptrick(x, f0, time_axis, fs, fft_size=n_fft)
    if mcep_dim is None or mcep_alpha is None:
        mcep_dim, mcep_alpha = _get_best_mcep_params(fs)
    mcep = pysptk.sp2mc(sp, mcep_dim, mcep_alpha)

    return mcep, f0


def _get_best_mcep_params(fs):
    if fs == 16000:
        return 23, 0.42
    elif fs == 22050:
        return 34, 0.45
    elif fs == 24000:
        return 34, 0.46
    elif fs == 44100:
        return 39, 0.53
    elif fs == 48000:
        return 39, 0.55
    else:
        raise ValueError(f"Not found the setting for {fs}.")


def load_pair(gen_path, gt_path):
    """Both clips as int16 at the same rate, as ESPnet reads them."""
    gen_x, gen_fs = sf.read(gen_path, dtype="int16")
    gt_x, gt_fs = sf.read(gt_path, dtype="int16")
    if gen_fs != gt_fs:
        raise ValueError(f"{gen_path} is {gen_fs} Hz but its recording {gt_path} is {gt_fs} Hz")
    return gen_x, gt_x, gen_fs


def mcd(gen_x, gt_x, fs):
    """MCD in dB over DTW-aligned SPTK mel-cepstra (evaluate_mcd.py)."""
    if min(len(gen_x), len(gt_x)) < N_FFT:
        return np.nan
    gen_mcep = sptk_extract(x=gen_x, fs=fs, n_fft=N_FFT, n_shift=N_SHIFT, mcep_dim=None, mcep_alpha=None)
    gt_mcep = sptk_extract(x=gt_x, fs=fs, n_fft=N_FFT, n_shift=N_SHIFT, mcep_dim=None, mcep_alpha=None)

    # DTW
    _, path = fastdtw(gen_mcep, gt_mcep, dist=spatial.distance.euclidean)
    twf = np.array(path).T
    gen_mcep_dtw = gen_mcep[twf[0]]
    gt_mcep_dtw = gt_mcep[twf[1]]

    # MCD
    diff2sum = np.sum((gen_mcep_dtw - gt_mcep_dtw) ** 2, 1)
    return np.mean(10.0 / np.log(10.0) * np.sqrt(2 * diff2sum), 0)


def log_f0_rmse(gen_x, gt_x, fs):
    """RMSE of natural-log F0 over frames voiced in both clips after DTW (evaluate_f0.py)."""
    if min(len(gen_x), len(gt_x)) < N_FFT:
        return np.nan
    gen_mcep, gen_f0 = world_extract(x=gen_x, fs=fs, f0min=F0_MIN, f0max=F0_MAX, n_fft=N_FFT, n_shift=N_SHIFT, mcep_dim=None, mcep_alpha=None)
    gt_mcep, gt_f0 = world_extract(x=gt_x, fs=fs, f0min=F0_MIN, f0max=F0_MAX, n_fft=N_FFT, n_shift=N_SHIFT, mcep_dim=None, mcep_alpha=None)

    # DTW
    _, path = fastdtw(gen_mcep, gt_mcep, dist=spatial.distance.euclidean)
    twf = np.array(path).T
    gen_f0_dtw = gen_f0[twf[0]]
    gt_f0_dtw = gt_f0[twf[1]]

    # Get voiced part
    nonzero_idxs = np.where((gen_f0_dtw != 0) & (gt_f0_dtw != 0))[0]
    if len(nonzero_idxs) == 0:
        return np.nan
    gen_f0_dtw_voiced = np.log(gen_f0_dtw[nonzero_idxs])
    gt_f0_dtw_voiced = np.log(gt_f0_dtw[nonzero_idxs])

    # log F0 RMSE
    return np.sqrt(np.mean((gen_f0_dtw_voiced - gt_f0_dtw_voiced) ** 2))


def score_pair(gen_path, gt_path):
    """(MCD, log-F0 RMSE) for one synthesized clip and its real recording."""
    gen_x, gt_x, fs = load_pair(gen_path, gt_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(mcd(gen_x, gt_x, fs)), float(log_f0_rmse(gen_x, gt_x, fs))
