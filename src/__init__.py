import sys as _sys

from . import feature_map as _feature_map

# Saved results (results_*/*.pkl) were pickled when this module was named
# `feature_map_1`; alias the old name so they still unpickle.
_sys.modules[__name__ + ".feature_map_1"] = _feature_map
