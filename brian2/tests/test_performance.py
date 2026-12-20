import pytest

from brian2 import NeuronGroup, prefs, run
from brian2.devices.device import runtime_device
from brian2.units import ms
from brian2.utils import performance
from brian2.utils.logger import BrianLogger, catch_logs
from brian2.utils.performance import get_slow_settings, log_slow_settings


def set_fast_settings():
    """
    Start from settings that are not slow, whatever the test run uses. This cannot be a
    fixture, since preferences are restored after the setup phase of a test.
    """
    prefs.codegen.target = "cython"
    prefs.codegen.loop_invariant_optimisations = True
    prefs.codegen.cpp.extra_compile_args = ["-O3"]
    BrianLogger._log_messages.clear()


@pytest.mark.codegen_independent
@pytest.mark.parametrize(
    "args,default,disabled",
    [
        (["-w", "-O3"], True, False),
        (["-O"], True, False),
        (["/Ox", "/w", "/MP"], True, False),
        (["-O3", "-O0"], False, True),
        (["-O0", "-Ofast"], True, False),
        (["/Od"], False, True),
        (["-w", "/openmp", "/Ob2"], True, True),
        ([], False, False),
    ],
)
def test_optimisation_disabled(args, default, disabled):
    assert performance._optimisation_disabled(args, default) == disabled


@pytest.mark.codegen_independent
def test_get_slow_settings():
    set_fast_settings()
    assert get_slow_settings(runtime_device) == []

    prefs.codegen.target = "numpy"
    (message,) = get_slow_settings(runtime_device)
    assert "codegen.target" in message

    prefs.codegen.loop_invariant_optimisations = False
    assert len(get_slow_settings(runtime_device)) == 2


@pytest.mark.codegen_independent
def test_get_slow_settings_compiler_args(monkeypatch):
    set_fast_settings()
    from brian2.codegen import cpp_prefs
    from brian2.devices.device import all_devices

    standalone = all_devices["cpp_standalone"]
    args = []
    monkeypatch.setattr(cpp_prefs, "get_compiler_and_args", lambda: ("unix", args))
    # Without any flag, only standalone mode compiles without optimisation
    assert get_slow_settings(runtime_device) == []
    assert "optimisation" in get_slow_settings(standalone)[0]
    args.append("-O0")
    assert "optimisation" in get_slow_settings(runtime_device)[0]
    # The compiler arguments and the target are only relevant if they are used
    prefs.codegen.target = "numpy"
    assert "codegen.target" in get_slow_settings(runtime_device)[0]
    assert len(get_slow_settings(runtime_device)) == 1
    args[:] = ["-O3"]
    assert get_slow_settings(standalone) == []


@pytest.mark.codegen_independent
def test_log_slow_settings():
    set_fast_settings()
    long_run = performance.LONG_RUN_TIME + 1
    with catch_logs(log_level="INFO") as logs:
        log_slow_settings(runtime_device, long_run)
    assert logs == []

    prefs.codegen.target = "numpy"
    with catch_logs(log_level="INFO") as logs:
        log_slow_settings(runtime_device, performance.LONG_RUN_TIME - 1)
    assert logs == []

    with catch_logs(log_level="INFO") as logs:
        log_slow_settings(runtime_device, long_run)
        log_slow_settings(runtime_device, long_run + 10)  # only logged once
    assert len(logs) == 1
    assert logs[0][0] == "INFO"
    assert logs[0][1].endswith("slow_settings")
    assert performance.CHECKLIST_URL in logs[0][2]


@pytest.mark.standalone_compatible
def test_slow_settings_after_run(monkeypatch):
    # Pretend that every run is a long run
    monkeypatch.setattr(performance, "LONG_RUN_TIME", 0.0)
    monkeypatch.setattr(performance, "get_slow_settings", lambda device: ["too slow"])
    BrianLogger._log_messages.clear()
    group = NeuronGroup(1, "dv/dt = -v/(10*ms) : 1", method="exact")
    with catch_logs(log_level="INFO") as logs:
        run(1 * ms)
    messages = [log for log in logs if log[1].endswith("slow_settings")]
    assert len(messages) == 1
    assert "too slow" in messages[0][2]


if __name__ == "__main__":
    test_slow_settings_after_run()
