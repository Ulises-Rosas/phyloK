#!/usr/bin/env python

import setuptools
from distutils.core import setup
from runpy import run_path

dependencies = [
    "numpy",
    "scipy",
    "phylokrr",
    "joblib"
]

with open('README.md') as readme_file:
    readme = readme_file.read()

setup(name = "phyloK",
     version = run_path("src/__init__.py")["__version__"],
    #   long_description = readme,
    #   long_description_content_type = 'text/markdown',
      packages = ['phyloK'],
      package_dir = {'phyloK': 'src'},
      entry_points = {'console_scripts': ['phylok=phyloK.cli:main']},
      python_requires='>=3.5',
      install_requires = dependencies,
      zip_safe = False,
      include_package_data=True,
      classifiers = [
          'Programming Language :: Python :: 3',
      ]
    )
