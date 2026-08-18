<p align="center">
  <img src="assets/robobatt-logo.png" width="220" alt="RoboBATT logo showing dual battery-pack, robot and actuator telemetry" />
</p>

<h1 align="center">RoboBATT</h1>

<p align="center"><strong>Robot Battery and Actuator Telemetry Traces</strong></p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.21853137"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.21853137.svg" alt="RoboBATT dataset DOI" /></a>
</p>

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

## Signal semantics

The deposited 10 Hz battery tables are a compact controller-side release and
alignment grid selected to reduce repeated rows. They contain host-carried BMS
reports, not verified 10 Hz battery measurements: the logs provide no BMS
response counter, update flag or independent response timestamp. Repeated rows
may therefore represent an unchanged report, controller repetition or caching.
The effective numerical update interval of the current field is substantially
longer than 0.1 s in these records.

The RBDC-A20 and RBDC-MC10 files are illustrative low-bandwidth BMS-current
replay profiles. They are not standardized battery duty cycles, and physical
battery-cycler import and command tracking were not validated.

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
also cite the RoboBATT dataset: Guo, F. & Liu, H. *RoboBATT: Multirate Robot
Battery and Actuator Telemetry Traces*. Version v1.0.0. Zenodo (2026).
https://doi.org/10.5281/zenodo.21853137
