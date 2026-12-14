"""
Helper functions to point out settings that slow down simulations.
"""

import re

from brian2.core.preferences import prefs
from brian2.utils.logger import get_logger

__all__ = ["get_slow_settings", "log_slow_settings"]

logger = get_logger(__name__)

#: Runs that take less time than this (in seconds) never trigger a message.
#: Compiling code can take tens of seconds, so for shorter runs the "slow" settings
#: are often the better choice.
LONG_RUN_TIME = 30.0

CHECKLIST_URL = "https://brian2.readthedocs.io/en/stable/user/performance.html"


def _optimisation_disabled(compiler_args, default):
    """
    Whether the compiler arguments switch off optimisation.

    Parameters
    ----------
    compiler_args : list of str
        The arguments, the last optimisation level takes precedence.
    default : bool
        The value to return if the arguments do not set an optimisation level.
    """
    levels = [
        arg[2:]
        for arg in compiler_args
        if re.fullmatch(r"-O([0-3dxsgz]|fast)?|/O[12dx]", arg)
    ]
    return levels[-1] in ("0", "d") if levels else default


def get_slow_settings(device):
    """
    Describe the current settings that can make long simulations slow.

    Parameters
    ----------
    device : `Device`
        The device that is used to run the simulation.

    Returns
    -------
    slow_settings : list of str
        One description (including what to do about it) for each setting. Empty if
        there is nothing to point out.
    """
    from brian2.codegen.cpp_prefs import get_compiler_and_args
    from brian2.devices.device import RuntimeDevice

    is_runtime = isinstance(device, RuntimeDevice)
    slow_settings = []
    if is_runtime and device.code_object_class().class_name == "numpy":
        slow_settings.append(
            "The simulation uses the 'numpy' code generation target. Compiled code is "
            "usually faster for long simulations: set the 'codegen.target' preference "
            "to 'cython', or use 'set_device(\"cpp_standalone\")' (both need a C++ "
            "compiler)."
        )
    else:
        compiler_args = get_compiler_and_args()[1]
        # In runtime mode, the compiler arguments are added to the arguments that were
        # used to compile Python, which switch on optimisation.
        if _optimisation_disabled(compiler_args, default=not is_runtime):
            slow_settings.append(
                "The C++ code is compiled without optimisation. Add an optimisation "
                "flag such as '-O3' (or '/Ox' for MSVC) to the "
                "'codegen.cpp.extra_compile_args' preferences."
            )
    if not prefs["codegen.loop_invariant_optimisations"]:
        slow_settings.append(
            "The 'codegen.loop_invariant_optimisations' preference is switched off. "
            "Set it to True (the default)."
        )
    return slow_settings


def log_slow_settings(device, run_time):
    """
    Log an info message if a simulation took long and used settings that can make
    simulations slow.

    Parameters
    ----------
    device : `Device`
        The device that was used to run the simulation.
    run_time : float
        The time it took to run the simulation, in seconds.
    """
    if run_time < LONG_RUN_TIME:
        return
    slow_settings = get_slow_settings(device)
    if slow_settings:
        items = "\n".join(f"  * {setting}" for setting in slow_settings)
        logger.info(
            f"The simulation took more than {LONG_RUN_TIME:.0f}s and the following "
            f"settings might have slowed it down:\n{items}\n"
            f"See {CHECKLIST_URL} for more ways to speed up simulations.",
            "slow_settings",
            once=True,
        )
