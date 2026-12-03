"""Generate figures for the Haxby dataset.

- figure of the stimuli
- figure of the events structure
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nilearn.datasets import fetch_haxby
from nilearn.plotting import plot_event

haxby_dataset = fetch_haxby(n_subjects=1, fetch_stimuli=True)

# Plot stimuli
stimulus_information = haxby_dataset.stimuli

for stim_type in stimulus_information:
    # skip control images, there are too many
    if stim_type != "controls":
        file_names = stimulus_information[stim_type]

        fig, axes = plt.subplots(6, 8)
        fig.suptitle(stim_type)

        for img_path, ax in zip(file_names, axes.ravel(), strict=False):
            ax.imshow(plt.imread(img_path), cmap="gray")

        for ax in axes.ravel():
            ax.axis("off")

    fig.savefig(
        Path(__file__).parent / "images" / f"haxby_stim-{stim_type}.png"
    )

# Build and plot a proper event structure for each run
labels = pd.read_csv(haxby_dataset.session_target[0], sep=" ")
conditions = labels["labels"].to_numpy()

run_labels = labels["chunks"].to_numpy()
unique_runs = labels["chunks"].unique()

events = []

for run in unique_runs:
    conditions_run = conditions[run_labels == run]
    n_scans = len(conditions_run)
    frame_times = haxby_dataset.t_r * np.arange(n_scans)
    duration = haxby_dataset.t_r * np.ones(n_scans)
    events_ = pd.DataFrame(
        {
            "onset": frame_times,
            "trial_type": conditions_run,
            "duration": duration,
        }
    )
    events.append(events_[events_.trial_type != "rest"])

plot_event(
    events, output_file=Path(__file__).parent / "images" / "haxby_events.png"
)
