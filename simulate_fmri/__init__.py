"""fMRI scans simulated with ArbEPI's own sampling schedules.

session.py   Raw data of a whole scan session (noise scan, EPIcal, deGRE,
             ArbEPI) for the real preprocess/ and recon/ to process: field
             map, ramp sampling, readout delay and odd/even phase, coil noise,
             physiological noise, BOLD as an R2* change.
               forward.py   the signal equation, evaluated per echo index
               phantom.py   BrainWeb and analytic phantoms, activation regions
               b0.py        field map from the head's susceptibility
               coils.py     receive array and noise covariance
               physio.py    physiological noise
               task.py      block paradigm and BOLD response
study.py     Repetitions of an experiment through preprocess/ and recon/.

from_real.py is a second source of truth files, which simulates no scanner: it
injects known activations into a real, fully sampled run (a real object, coils
and field; needs only the recon extra).

protocol.py reads scan_info.mat. Every output carries its ground truth in
analyze/score.py's layout, which scores a reconstruction against it. See
README.md in this folder.
"""
