# Data-processing pipeline

Author: Feng Guo.

These scripts document the pre-release processing sequence. They require the
original logger exports and may require path changes for another installation.
The top-level reproduction and validation scripts operate directly on the
deposited Zenodo dataset.

1. `build_native_motor_release.py`
2. `build_bms_event_tables.py`
3. `build_submission_10hz_dataset.py`
4. `motion_segmentation.py`
5. `build_submission_derived_data.py`
6. `build_measurement_validation.py`
7. `build_battery_test_profiles.py`
8. `build_motor_focused_figure_data.py`
9. `finalize_submission_dataset.py`
