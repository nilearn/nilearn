.. _haxby:

Haxby dataset
=============

Access
------
See :func:`nilearn.datasets.fetch_haxby`.

Notes
-----
This is a block-design fMRI dataset from a study on face and object representation
in human ventral temporal cortex.
It consists of 6 subjects with 12 runs per subject.
In each run, the subjects passively viewed grayscale images of eight object categories,
grouped in 24s blocks separated by rest periods.

.. figure:: ../../images/haxby_stim-faces.png
   :scale: 80
   :align: center

   Face stimuli

.. figure:: ../../images/haxby_stim-cats.png
   :scale: 80
   :align: center

   Cat stimuli

.. figure:: ../../images/haxby_events.png
   :align: center

   Events structure across runs

Each image was shown for 500ms and was followed by a 1500ms inter-stimulus interval.
Full-brain fMRI data were recorded with a volume repetition time of 2.5s,
thus, a stimulus block was covered by roughly 9 volumes.

For a complete description of the experimental design, fMRI acquisition parameters,
and previously obtained results see the references below.

Run 8 in subject 5 does not contain any task labels.
The anatomical image for subject 6 is unavailable.

See :footcite:t:`Haxby2001`.

Content
-------
.. nilearn_dataset_content:: haxby

See Also
--------
More information about its structure :
http://dev.pymvpa.org/datadb/haxby2001.html

References
----------
.. footbibliography::

License
-------
.. nilearn_dataset_license:: haxby
