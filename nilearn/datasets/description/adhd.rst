.. _adhd_dataset:

ADHD dataset
============

Access
------
See :func:`nilearn.datasets.fetch_adhd`.

Notes
-----
Part of the 1000 Functional Connectome Project.

Includes preprocessed data from a single participant (``0010042``), hosted on Zenodo.

Project was coordinated by Michael P. Milham.

For more information about this dataset's structure:
http://fcon_1000.projects.nitrc.org/indi/adhd200/index.html

See :footcite:t:`ADHDdataset`.

Content
-------
    :'func': Path to the Nifti image of the :term:`resting-state` data
    :'confounds': Path to the CSV file containing the nuisance variables
    :'t_r': Repetition time of the functional data

References
----------

.. footbibliography::

License
-------
usage is unrestricted for non-commercial research purposes.
