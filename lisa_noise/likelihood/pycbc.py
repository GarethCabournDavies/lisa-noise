# Licensed under an apache style license -- see LICENSE.md

from .likelihood import log_likelihood

try:
    from pycbc.inference.models import BaseModel
except ImportError:
    raise ImportError(
        "Unable to import pycbc. Not able to use the likelihood wrapper for "
        "the pycbc python package"
    )


class Likelihood(BaseModel):
    """Wrapper for the lisa-noise likelihood object compatible with the
    pycbc python package
    """

    def _loglikelihood(self):
        return log_likelihood(self.current_params)
