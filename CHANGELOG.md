# CHANGELOG

## Version 3.0.0

### Enhancements

* Added command line interface and made code pip-installable (#PR 1 and 2).
* Added 'orcl_penalty_time' to command line interface to allow the user to set a custom time interval to recheck a busy oracle process (#PR 3).

### Fixes

* Fixed typo in 'dynamic_orcale_list' keyword (#PR 1).
* Changed `dtype` to `numpy` types to avoid crashes (#PR 4).
* Fixed typo in `mpi4py` dependency in `pyproject.toml` (#PR 5).

### Breaking Changes

* Added command line interface and made code pip-installable (#PR 1 and 2).

### Code Maintenance

* Split up kernel interfaces into separate modules to facilitate testing (#PR 5).
* Process assignment was moved to a separate module, refactored and tests were added (#PR 6)

