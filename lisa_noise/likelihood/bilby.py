# Licensed under an apache style license -- see LICENSE.md

from .likelihood import log_likelihood
try:
    import bilby
except ImportError:
    raise ImportError(
        "Unable to import bilby. Not able to use the likelihood wrapper for "
        "the bilby python package"
    )


class Likelihood(bilby.core.likelihood.Likelihood):
    """Wrapper for the lisa-noise likelihood object compatible with the
    bilby python package
    """
    def log_likelihood(self, parameters=None):
        """Calculate and return the log likelihood for parameters
        """
        return log_likelihood(parameters)

    def noise_log_likelihood(self):
        """Calculate and return the noise log likelihood
        """
        return 0
