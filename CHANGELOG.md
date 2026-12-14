# Changelog for ndx-pose

## Upcoming

### Bug fixes
- Fixed reading files written with ndx-pose < 0.4.0, which store the camera link of `PoseEstimation` under the
  name of the camera (e.g., `camera1`) instead of `device`. `PoseEstimation.device` is now set from the single
  linked `Device` instead of relying on HDMF to fill the named link by type, which HDMF no longer does
  (hdmf-dev/hdmf#1598). Without this fix, `PoseEstimation.device` is `None` for these files with newer HDMF.
  @oruebel (#72)

## ndx-pose 0.4.0 (September 30, 2026)

### Breaking changes
- Passing the deprecated `nodes` and `edges` constructor arguments to create a new `PoseEstimation` object
  raises a `ValueError`. The `Skeleton` built from them has no parent, so writing the object fails with an
  `OrphanContainerBuildError` unless that `Skeleton` is separately added to the NWBFile (e.g., by placing
  `PoseEstimation.skeleton` in a `Skeletons` object). Code that relies on that pattern must be updated.
  Construct a `Skeleton`, place it in a `Skeletons` object in the NWBFile, and pass it as `skeleton`. Files written before ndx-pose 0.2.0, which store `nodes` and `edges` on the
  `PoseEstimation` group, still read as before. @rly (#65)
- Reading an NWB file written with ndx-pose < 0.4.0 in which a single `PoseEstimation` object links more than
  one camera `Device` raises an error. A `PoseEstimation` object covers one camera view as of 0.4.0, so there
  is no single `device` to assign those links to. Store each camera view as its own `PoseEstimation` object
  inside a `MultiCameraPoseEstimation` object. Files in which a `PoseEstimation` object links zero or one
  camera `Device` are unaffected and read as before, with the linked camera available as
  `PoseEstimation.device`. @alessandratrapani (#57)
- The `subject` constructor argument of `Skeleton` is deprecated and raises a `DeprecationWarning` when set,
  in favour of a new optional `subject` field on `PoseEstimation` and `MultiCameraPoseEstimation`, a
  `DynamicTableRegion` selecting the row of a subjects table that describes the subject. A `Skeleton` describes
  a morphology and may be shared by several subjects, so it cannot say which one. The field is still read from
  existing files without warning. A `PoseEstimation` inside a `MultiCameraPoseEstimation` must leave `subject`
  unset or select the same row of the same table. @h-mayorquin (#66)

### New neurodata types
- Added `CalibratedCamera` neurodata type, a `Device` extended with intrinsic and extrinsic calibration
  parameters (intrinsic matrix, rotation matrix, translation vector, distortion coefficients) for that
  single camera. Because it is a `Device`, it is added once to the NWBFile and can be linked to by
  reference from multiple `PoseEstimation` objects (e.g., one per subject in a multi-subject recording
  session such as sDANNCE), so the camera rig and its calibration are never duplicated and there is no
  row-order matching to maintain. @alessandratrapani (#57)
- Added `MultiCameraPoseEstimation` neurodata type for storing 3D world-space pose estimates from
  multi-camera setups (e.g. DANNCE, Anipose). It contains `PoseEstimationSeries` in world coordinates,
  one `PoseEstimation` per camera view, and an optional link to a `Skeleton`. @alessandratrapani (#57)
- `PoseEstimation` now represents pose estimates from a single camera view (it links to at most one
  `Device`, ideally a `CalibratedCamera`), so it can be reused directly as the per-camera child of
  `MultiCameraPoseEstimation` instead of introducing a separate, largely overlapping type for that
  purpose. The `devices` constructor argument (a list) is deprecated in favor of the singular `device`
  argument; passing more than one device now raises an error. @alessandratrapani (#57)

### Minor updates
- Bumped the minimum supported `pynwb` to 4.0.0 (and `hdmf` to 6.1.0). `num_samples` on `ImageSeries` and the
  requirement to set it for external, rate-timed videos are only available in pynwb 4.0. @rly (#62)
- The `original_videos`, `labeled_videos`, and `dimensions` constructor arguments of `PoseEstimation` are
  deprecated and raise a `DeprecationWarning` when set. Use the `source_video` and `labeled_video` links,
  which reference an `ImageSeries` in the NWBFile and carry the pixel dimensions in its `dimension` field.
  The three fields are still read from existing files without warning. The check that the number of video
  paths and dimension pairs matches the number of camera devices, which warned since 0.2.0, is removed:
  a `PoseEstimation` object covers one camera view as of 0.4.0. @alessandratrapani (#57)
- `ndx_pose.testing.mock.mock_PoseEstimation` defaults `original_videos`, `labeled_videos`, and `dimensions`
  to `None` instead of sample values, so the mock no longer triggers the deprecation warnings for those three
  arguments. Pass them explicitly to exercise the deprecated fields. @alessandratrapani (#57)
- Passing an empty list as the deprecated `devices` constructor argument of `PoseEstimation` no longer raises a
  `DeprecationWarning`. An empty list carries no device, so it is not a use of the deprecated behavior.
  @rly (#65)
- The default `pose_estimation_series` of `ndx_pose.testing.mock.mock_PoseEstimation` hold (x, y) positions in
  pixel space, matching the single camera view that a `PoseEstimation` object represents. @rly (#65)
- `license` in `pyproject.toml` is the SPDX expression `BSD-3-Clause` (PEP 639), and `LICENSE.txt` is recorded
  in `license-files` and bundled in the wheel. @rly (#65)
- `src/spec/create_extension_spec.py` defines `CalibratedCamera` and `MultiCameraPoseEstimation` and the
  updated `PoseEstimation`, and the YAML in `spec/` is regenerated from it. @rly (#64)
- The dimensions of `CalibratedCamera.intrinsic_matrix` and `CalibratedCamera.rotation_matrix` are named
  `row` and `column`. @rly (#68)

### Bug fixes
- Set `num_samples` on the external `ImageSeries` objects used in the mocks, tests, and examples. pynwb 4.0
  requires `num_samples` when `format='external'` and timing is specified with `rate`, because the empty data
  array cannot be used to infer the number of frames. @rly (#62)
- `PoseEstimation` now raises when `source_software_version` is set without `source_software`. The version is
  stored as an attribute on the `source_software` dataset, so it was previously dropped silently on roundtrip.
  @h-mayorquin (#63)
- The `confidence` dataset of `PoseEstimationSeries` is optional in the schema, matching the Python API, where
  it defaults to `None`. A `PoseEstimationSeries` written without `confidence` can be read without importing
  `ndx_pose`. Files written with ndx-pose < 0.4.0 that lack `confidence` still record it as required in their
  cached spec, so reading them requires importing `ndx_pose`. Fixes #61. @rly (#68)


## ndx-pose 0.3.0 (June 2, 2026)

### Schema changes
- Added optional `source_video` and `labeled_video` links on `PoseEstimation` that reference an `ImageSeries`
  in the NWBFile, providing a formal alternative to the fragile string paths in `original_videos` and
  `labeled_videos`. @h-mayorquin (#56)

### Bug fixes
- Tests were updated to account for a change in the format of warnings from HDMF 4.1.0. @rly (#49)
- Improved documentation. @h-mayorquin (#50)
- Fixed the docstring of the `PoseEstimation` `name` constructor argument, which duplicated the `description`
  docstring. @rly (#58)
- `PoseEstimation.nodes` and `PoseEstimation.edges` now raise an informative error instead of an `AttributeError`
  when the object has no `Skeleton`. @rly (#58)
- Fixed `mock_source_frame` to generate a name when none is provided, instead of passing `None` to `RGBImage`. @rly (#58)
- Documented the `source_video` and `labeled_video` links on `PoseEstimation` in the README diagrams and the
  pose-estimation example, and corrected the `source_software` field name (previously shown as `scorer_software`).
  @rly (#59)

### Minor updates
- Added testing on Python 3.14 and the corresponding PyPI classifier. @rly (#58)
- Updated copyright dates to 2026 and aligned the author lists in `LICENSE.txt` and the docs with `pyproject.toml`.
  @rly (#58)
- Removed the obsolete `importlib_resources` import fallback and added the missing `ndx_pose.testing` package init.
  @rly (#58)
- Removed placeholder project URLs from `pyproject.toml`. @rly (#58)
- Updated GitHub Actions to current major versions (`checkout` v6, `setup-python` v6, `ruff-action` v4,
  `codecov-action` v6) and switched the single-version workflows to Python 3.14. @rly (#59)
- Removed the deprecated `sphinx_rtd_theme.get_html_theme_path()` call from the docs config and registered the
  theme via `extensions`. @rly (#59)
- Regenerated the spec YAML files with the latest `ruamel.yaml`, which changed the line wrapping of the docstrings.
  The schema content is unchanged. @rly (#60)
- Documented the development installation (`pip install -e . --group dev`) in the README. @rly (#60)


## ndx-pose 0.2.2 (May 7, 2025)

The 0.2.0 schema has not changed, but the surrounding infrastructure and Python API has changes:

### Bug fixes
- Treat deprecation warnings as warnings instead of errors. @pauladkisson (#41)

### Minor updates
- Replaced `pip install -r requirements-dev.txt` with `pip install ".[dev]"` and added `pip install ".[test]"` and `pip install ".[docs]"`. @rly (#44)
- Replaced `pip install -r requirements-min.txt` with `pip install ".[min-reqs]"`. @rly (#44)
- Updated GitHub Actions workflows. @rly (#44)
 
## ndx-pose 0.2.1 (September 26, 2024)

### Bug fixes
- Fixed missing files in source distribution (`.tar.gz`). @rly (#35)

## ndx-pose 0.2.0 (September 26, 2024)

### Major changes
- Added support for storing training data in the new `PoseTraining` neurodata type and other new types.
  @roomrys, @CBroz1, @rly, @talmo, @eberrigan (#7, #21, #24)
- Deprecated the `nodes` and `edges` constructor arguments and fields from the `PoseEstimation` neurodata type to
  support linking to the same `Skeleton` object from a `PoseEstimation` object and pose training data.
  @rly (#7, #24, #33)
  - Data from `ndx-pose` versions before `0.2.0` can still be read; a temporary `Skeleton` object with name 
    "subject" will be created and the `nodes` and `edges` fields will be populated with the data from 
    the `PoseEstimation` object.
  - Instead of using the `nodes` and `edges` fields, you should now use a `Skeleton` object:
    - Create a `Skeleton` object with those nodes and edges.
    - Create a `Skeletons` container object and pass the `Skeleton` object to that.
    - Add the `Skeletons` object to your "behavior" processing module (at the same level as the `PoseEstimation` object).
    - Pass the `Skeleton` object to the `PoseEstimation` constructor.
- Added ability to link a `PoseEstimation` object to one or more camera devices. If the number of original videos,
  labeled videos, or dimensions does not equal the number of camera devices when creating the object not from a file,
  a `DeprecationWarning` will be raised. @rly (#33)

### Minor changes
- Made `PoseEstimation.confidence` optional. @h-mayorquin (#11)

## ndx-pose 0.1.1 (January 26, 2022)

The schema is unchanged, but the Python package has been updated.

### Bug fix
- Remove hdmf-docutils as an installation dependency. @rly (#6)

## ndx-pose 0.1.0 (January 26, 2022)

Initial release including `PoseEstimation` and `PoseEstimationSeries` neurodata types.
