#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 23 11:29:33 2026

@author: mlzimmermann
"""

import numpy as np
import pandas as pd
from scipy import signal
import os
import argparse
from scipy.signal import butter, filtfilt


def extract_window(timeseries, epoch_start_sample, n_minutes, Fs):
    """
    Extract a fixed duration of data starting at epoch_start_sample.

    Parameters
    ----------
    timeseries : np.ndarray, shape (n_samples, n_rois)
        Full timeseries for one subject.
    epoch_start_sample : int
        Sample index to start extraction from (0-based).
        Default is 10000 (skip first 10 seconds at 1000 Hz).
    n_minutes : float
        Duration of data to extract in minutes (default 3 minutes =
        180,000 samples at 1000 Hz).
    Fs : float
        Sampling frequency in Hz.

    Returns
    -------
    window : np.ndarray, shape (n_window_samples, n_rois)
        Extracted timeseries window.
    """
    total_samples = int(n_minutes * 60 * Fs)  # 180,000 for 3 min at 1000 Hz
    epoch_end     = epoch_start_sample + total_samples

    if timeseries.shape[0] < epoch_end:
        raise ValueError(
            f"Timeseries has only {timeseries.shape[0]} samples, "
            f"but {epoch_end} are needed ({epoch_start_sample} skip "
            f"+ {total_samples} for {n_minutes} min at {Fs} Hz)."
        )

    return timeseries[epoch_start_sample:epoch_end, :]


def epoch_timeseries(timeseries, epoch_start_sample=10000, segment_length=10000, n_minutes=3, Fs=1000):
    """
    Extract a fixed duration of data starting at epoch_start_sample and
    split it into non-overlapping segments of segment_length samples.

    Parameters
    ----------
    timeseries : np.ndarray, shape (n_samples, n_rois)
        Full timeseries for one subject.
    epoch_start_sample : int
        Sample index to start extraction from (0-based).
        Default corresponds to skipping the first 10 seconds.
    segment_length : int
        Number of samples per segment. Default is 1000 (1 second at 1000 Hz).
    n_minutes : float
        Duration of data to extract in minutes. Default is 3 minutes.
    Fs : float
        Sampling frequency in Hz.

    Returns
    -------
    segments : list of np.ndarray, each of shape (segment_length, n_rois)
        Non-overlapping segments of the timeseries.
    """
    total_samples  = int(n_minutes * 60 * Fs)   # 180,000 for 3 min at 1000 Hz
    epoch_end      = epoch_start_sample + total_samples
    n_segments     = total_samples // segment_length  # 180 segments

    if timeseries.shape[0] < epoch_end:
        raise ValueError(
            f"Timeseries has only {timeseries.shape[0]} samples, "
            f"but {epoch_end} are needed ({epoch_start_sample} skip "
            f"+ {total_samples} for {n_minutes} min at {Fs} Hz)."
        )

    # Extract the 3-minute window
    window = timeseries[epoch_start_sample:epoch_end, :]

    # Split into non-overlapping segments of segment_length
    segments = [
        window[i * segment_length : (i + 1) * segment_length, :]
        for i in range(n_segments)
    ]

    return segments

def bandpass_filter(timeseries, Fs, thres1, thres2):
    """
    Apply a zero-phase Butterworth bandpass filter to a multichannel timeseries.

    Uses a 4th-order Butterworth filter applied forward and backward (via
    scipy's filtfilt) to achieve zero phase distortion. Designed as a
    preprocessing step before Hilbert-based connectivity measures such as PLI.

    Parameters
    ----------
    timeseries : np.ndarray, shape (n_samples, n_rois)
        Raw input signal. Rows are timepoints, columns are ROIs/channels.
    Fs : float
        Sampling frequency in Hz (e.g. 1000 for MEG data sampled at 1 kHz).
    thres1 : float
        Lower cutoff frequency in Hz (e.g. 8 for the alpha band).
    thres2 : float
        Upper cutoff frequency in Hz (e.g. 30 for the beta band).

    Returns
    -------
    filtered : np.ndarray, shape (n_samples, n_rois)
        Band-filtered signal with the same shape as the input.

    Notes
    -----
    - The Nyquist frequency is Fs/2, so thres2 must be strictly less than Fs/2
      (e.g. < 500 Hz for Fs=1000).
    - filtfilt processes all columns simultaneously when axis=0 is set,
      so no explicit loop over ROIs is needed.
    - Unlike FFT-based filtering, Butterworth filters have a smooth roll-off
      rather than hard frequency cutoffs. This produces a cleaner analytic
      signal when used upstream of scipy.signal.hilbert().
    """
    
    nyq = Fs / 2
    b, a = butter(4, [thres1 / nyq, thres2 / nyq], btype='band')
    return filtfilt(b, a, timeseries, axis=0)


def fft_filt(timeseries, Fs, thres1, thres2):
    """
    Filters timeseries between the given frequency bands (thres1 and thres2).
    
    Parameters:
        timeseries : np.ndarray, shape (n_samples, n_rois)
        Fs         : float, sampling frequency (e.g. 1000 Hz)
        thres1     : float, lower frequency bound (Hz)
        thres2     : float, upper frequency bound (Hz)
        nr_rois    : int, number of ROIs (columns) to process
    
    Returns:
        f : np.ndarray, shape (n_samples, nr_rois), band-filtered signals
        
    N.B. this is the code translated from matlab.
    """
    n_samples, nr_rois = timeseries.shape
    f = np.zeros((n_samples, nr_rois))

    # Frequency axis matching MATLAB's convention
    freq = np.arange(1, n_samples + 1) * (Fs / n_samples)

    # Find indices closest to the frequency thresholds
    inx_thr1 = np.argmin(np.abs(freq - thres1))
    inx_thr2 = np.argmin(np.abs(freq - thres2))

    for roi in range(nr_rois):
        xdft = np.fft.fft(timeseries[:, roi])

        # Zero out all frequencies outside the band of interest,
        # mirroring the MATLAB zeroing of both the positive and negative
        # frequency components
        xdft[:inx_thr1] = 0                               # below lower bound
        xdft[inx_thr2 : n_samples - inx_thr2] = 0         # between upper bound and its mirror
        xdft[n_samples - inx_thr1 : ] = 0                  # above mirror of lower bound

        # Inverse FFT  take real part (equivalent to MATLAB's ifft(...,'symmetric'))
        f[:, roi] = np.fft.ifft(xdft).real

    return f

def reduce_rois(timeseries, idx1, idx2):
    """
    Reduce the nummber of ROI timeseries between a range (given by idx1 and idx2)
    Arguments:
        timeseries : np.ndarray, shape (n_samples, n_rois)
	idx1       : int, lower ROI index  (0 - idx1)
	idx2       : int, upper ROI index  (idx1 + 1 - nr_rois)
    Returns: 
       f : np.ndarray, shape (n_samples, idx1:idx2+1), extracted ROI signals
    """
    return timeseries[:, :, idx1:idx2+1]
    

def main():
    parser = argparse.ArgumentParser()

    # global arguments
    parser.add_argument("--timeseries", help="Path to ASC file")
    parser.add_argument("--Fs", type=float, default=1000)

    # task selector
    parser.add_argument("--task", required=True,
                        choices=["extract", "segment", "bandpass", "filter", "reduce"])

    # task-specific arguments
    parser.add_argument("--epoch_start_sample", type=int, default=10000)
    parser.add_argument("--n_minutes", type=float, default=3)
    parser.add_argument("--segment_length", type=int, default=10000)
    parser.add_argument("--thres1", type=float)
    parser.add_argument("--thres2", type=float)
    parser.add_argument("--idx1", type=int)
    parser.add_argument("--idx2", type=int)
    parser.add_argument("--outfile", required=True)

    args = parser.parse_args()

    # load data 
    if args.timeseries.endswith(".npy"):
        ts = np.load(args.timeseries)
    else:
        ts = np.loadtxt(args.timeseries)

    # dispatch
    if args.task == "extract":
        print("Extracting window...")
        window = extract_window(ts,
                                args.epoch_start_sample,
                                args.n_minutes,
                                args.Fs)
        print(f"Window shape: {window.shape}")
        np.save(args.outfile, window)
        print(f"Saved window to {args.outfile}")

    elif args.task == "segment":
        print("Segmenting window...")
        segments = epoch_timeseries(ts,
                                    args.epoch_start_sample,
                                    args.segment_length,
                                    args.n_minutes,
                                    args.Fs)
        print(f"Number of segments: {len(segments)}")
        np.save(args.outfile, segments)
        print(f"Saved segments to {args.outfile}")

    elif args.task == "bandpass":
        print("Bandpassing segments...")
        bandpassed = bandpass_filter(ts,
                                     args.Fs,
                                     args.thres1,
                                     args.thres2)
        print(f"Bandpassed shape: {bandpassed.shape}")
        np.save(args.outfile, bandpassed)
        print(f"Saved filtered output to {args.outfile}")


    elif args.task == "filter":
        print("Filtering segments...")
        filtered = bandpass_filter(ts,
                                   args.Fs,
                                   args.thres1,
                                   args.thres2)
        print(f"Filtered shape: {filtered.shape}")
        np.save(args.outfile, filtered)
        print(f"Saved filtered output to {args.outfile}")
    
    
    elif args.task == "reduce":
        print("Reducing ROIs...")
        reduced = reduce_rois(ts,
                              args.idx1,
                              args.idx2)
        print(f"Reduced shape: {reduced.shape}")
        np.save(args.outfile, reduced)
        print(f"Saved reduced output to {args.outfile}")
    
    print("Task completed")

if __name__=="__main__":
    main()
