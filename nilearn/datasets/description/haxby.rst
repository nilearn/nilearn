.. _haxby:

Haxby dataset
=============

Access
------
See :func:`nilearn.datasets.fetch_haxby`.

Notes
-----
In the Haxby experiment, subjects were presented visual stimuli from
different categories. We are going to predict which category the subject is
seeing from the :term:`fMRI` activity recorded in regions of the ventral visual system.
Significant prediction shows that the signal in the region contains
information on the corresponding category.

Results from a classical :term:`fMRI` study that investigated the differences between
the neural correlates of face versus object processing in the ventral visual
stream.
Face and object stimuli showed widely distributed and overlapping response patterns.

Run 8 in subject 5 does not contain any task labels.
The anatomical image for subject 6 is unavailable.

See :footcite:t:`Haxby2001`.

Content
-------
.. nilearn_dataset_content:: haxby

See Also
--------
For more information see:
PyMVPA provides a tutorial using this dataset :
http://www.pymvpa.org/tutorial.html

More information about its structure :
http://dev.pymvpa.org/datadb/haxby2001.html

See `additional information
<https://www.science.org/doi/10.1126/science.1063736>`

References
----------
.. footbibliography::

License
-------
.. nilearn_dataset_license:: haxby
