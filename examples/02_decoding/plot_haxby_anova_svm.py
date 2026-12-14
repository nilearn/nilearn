"""
Decoding with ANOVA + SVM
=========================

This example does a simple but efficient decoding face vs house
in the Haxby dataset:
using a feature selection, followed by an SVM.

.. admonition:: dataset

    This example uses the :ref:`Haxby dataset <haxby>`.
"""

import warnings

warnings.filterwarnings(
    "ignore", message="The provided image has no sform in its header."
)

# %%
# Retrieve the files of the Haxby dataset
# ---------------------------------------
from nilearn.datasets import fetch_haxby

haxby_dataset = fetch_haxby()
func_img = haxby_dataset.func[0]

print(haxby_dataset.description.content.func)
print(f"Functional nifti image (4D) is located at: {func_img}")

# %%
# Load the events structure
# -------------------------
import pandas as pd

print(haxby_dataset.description.content.session_target)
labels = pd.read_csv(haxby_dataset.session_target[0], sep=" ")

conditions = labels["labels"]

run_labels = labels["chunks"]

# %%
# Restrict to the conditions of interest
# --------------------------------------
condition_mask = conditions.isin(["face", "house"])

conditions = conditions[condition_mask]
# Confirm that we now have 2 conditions
assert len(conditions.unique()) == 2

run_labels = run_labels[condition_mask]

# %%
# Because the data is in one single large 4D image,
# we need to use index_img to do the split easily.
from nilearn.image import index_img

func_img = index_img(func_img, condition_mask)


# %%
# :term:`ANOVA` pipeline with :class:`~nilearn.decoding.Decoder` object
# ---------------------------------------------------------------------
#
# Nilearn Decoder object aims to provide smooth user experience by acting as a
# pipeline of several tasks: preprocessing with NiftiMasker, reducing dimension
# by selecting only relevant features with :term:`ANOVA`
# -- a classical univariate feature selection based on F-test,
# and then decoding with different types of estimators
# (in this example is Support Vector Machine with a linear kernel)
# on nested cross-validation.
from nilearn.decoding import Decoder

# Here we select the best 500 voxels of each fold of the cross-validation
screening_n_features = 500
screening_percentile = None

mask_img = haxby_dataset.mask
decoder = Decoder(
    estimator="svc",
    mask=mask_img,
    smoothing_fwhm=4,
    screening_percentile=screening_percentile,
    screening_n_features=screening_n_features,
    scoring="accuracy",
    verbose=2,
)

# %%
# Fit the decoder and predict
# ---------------------------
decoder.fit(func_img, conditions)
y_pred = decoder.predict(func_img)

# %%
# Inspect the decoder's internal cross-validation scores
# ------------------------------------------------------
# Define the cross-validation scheme used for validation. Here we use a
# LeaveOneGroupOut cross-validation on the run group which corresponds to a
# leave a run out scheme, then pass the cross-validator object
# to the cv parameter of decoder.leave-one-session-out.
# For more details please take a look at:
# :ref:`sphx_glr_auto_examples_00_tutorials_plot_decoding_tutorial.py`.
from sklearn.model_selection import LeaveOneGroupOut

cv = LeaveOneGroupOut()

decoder = Decoder(
    estimator="svc",
    mask=mask_img,
    screening_percentile=screening_percentile,
    screening_n_features=screening_n_features,
    scoring="accuracy",
    cv=cv,
    verbose=2,
)
# Compute the prediction accuracy for the different folds (i.e. run)
decoder.fit(func_img, conditions, groups=run_labels)

# These internal scores are used for model selection.
print(decoder.cv_scores_["face"])

# %%
# Evaluate the decoder on held-out runs
# -------------------------------------
# Use :func:`~nilearn.decoding.cross_val_decoder_score` to evaluate the full
# decoder with an outer cross-validation loop. Each outer fold fits a fresh
# clone, including its masker, feature selection, and internal model selection.
# The returned scores measure prediction accuracy on runs that were held out
# from all these steps.
#
# We use three outer folds to limit computation.
# ``groups`` keeps runs together in the outer splits,
# while ``params`` also passes the training runs
# to the decoder's internal ``LeaveOneGroupOut`` splitter.
# Thus, runs remain separate in both cross-validation loops.
from sklearn.model_selection import GroupKFold

from nilearn.decoding import cross_val_decoder_score

scores = cross_val_decoder_score(
    decoder,
    func_img,
    conditions,
    cv=GroupKFold(n_splits=3),
    groups=run_labels,
    params={"groups": run_labels},
    scoring="accuracy",
)

# %%
print(f"Held-out run accuracies: {scores}")
print(f"Mean accuracy: {scores.mean():.3f} +/- {scores.std():.3f}")
# The original decoder remains fitted on all runs for visualization below.

# %%
# Visualize the results
# ---------------------
# Look at the SVC's discriminating weights using
# :class:`~nilearn.plotting.plot_stat_map`
weight_img = decoder.coef_img_["face"]
from nilearn.plotting import plot_stat_map, show

plot_stat_map(weight_img, bg_img=haxby_dataset.anat[0], title="SVM weights")

show()

# %%
# Or we can plot the weights using :class:`~nilearn.plotting.view_img` as a
# dynamic html viewer
from nilearn.plotting import view_img

view_img(weight_img, bg_img=haxby_dataset.anat[0], title="SVM weights", dim=-1)

# %%
# Saving the results as a Nifti file may also be important
from pathlib import Path

output_dir = Path.cwd() / "results" / "plot_haxby_anova_svm"
output_dir.mkdir(exist_ok=True, parents=True)
print(f"Output will be saved to: {output_dir}")
weight_img.to_filename(output_dir / "haxby_face_vs_house.nii")

# sphinx_gallery_dummy_images=1
