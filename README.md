# RoboBATT

[![RoboBATT dataset DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21853137.svg)](https://doi.org/10.5281/zenodo.21853137)

Author: **Feng Guo**  
Contact: `feng.guo@vito.be`  
License: MIT

RoboBATT means **Robot Battery and Actuator Telemetry Traces**. This
`robobatt-dataset` repository contains the custom Python code used to process,
validate and visualize the dataset described in *RoboBATT: multirate
battery-pack and actuator telemetry from two repeated robot routines*. The
research data are not stored in GitHub. Download the authoritative full dataset
from Zenodo and extract it before running the public reproduction command.

Dataset record: [Zenodo DOI 10.5281/zenodo.21853137](https://doi.org/10.5281/zenodo.21853137)

## Repository contents

- `reproduce_public_artifacts.py`: validates the full release and regenerates
  manuscript Figures 2-7.
- `plot_publication_figures.py`: creates PNG, PDF and editable SVG figures from
  deposited source tables.
- `validate_public_release.py`: checks the 10 Hz tables, derived products,
  field dictionary, profiles, segmentation and release manifest.
- `validate_native_motor_release.py`: checks native HDF5 row counts, channel
  widths, timing, mappings and checksums.
- `pipeline/`: source-reduction and release-construction scripts used before
  the public dataset was frozen.

## Reference environment

The reference build used Python 3.9.13.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The equivalent Conda environment is recorded in `environment.yml`.

## Reproduce figures and validation

Run the following command from this repository, replacing the path with the
extracted authoritative Zenodo dataset folder:

```bash
DATASET_ROOT=/path/to/robobatt_full_release_v1.0.0
python reproduce_public_artifacts.py --dataset-root "$DATASET_ROOT"
```

The command first validates the deposited files, then regenerates Figures 2-7
under the dataset's `publication_figures/` directory, and finally repeats the
semantic validators without manifest checks to allow regenerated figures.

## Pipeline scope

The nine scripts in `pipeline/` document conversion from the original logger
exports through native HDF5, aligned 10 Hz tables, cycle catalogues, validation
records and illustrative current-only profiles. Those source-reduction stages
refer to the original workspace layout and require the original logger exports;
adjust the path constants before applying them to another installation. Public
figures and validation can be reproduced directly from the Zenodo release
without the original JSON text logs.

## Citation

Use `CITATION.cff` to cite this software. When using the telemetry records,
also cite the RoboBATT dataset: Liu, H., Guo, F. & Xiao, S. *RoboBATT:
Multirate Robot Battery and Actuator Telemetry Traces*. Zenodo (2026).
https://doi.org/10.5281/zenodo.21853137
