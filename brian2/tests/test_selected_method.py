from brian2 import Network, NeuronGroup, ms, prefs
from brian2.stateupdaters.base import StateUpdateMethod


def custom_euler(equations, variables, method_options=None):
    return StateUpdateMethod.stateupdaters["euler"](equations, variables, method_options)


def test_neuron_group_records_selected_method():
    previous = prefs.codegen.target
    prefs.codegen.target = "numpy"
    try:
        linear = NeuronGroup(1, "dv/dt = -v / (10 * ms) : 1")
        nonlinear = NeuronGroup(1, "dv/dt = -v**2 / (10 * ms) : 1")
        explicit = NeuronGroup(1, "dv/dt = -v / (10 * ms) : 1", method="HeUn")
        custom = NeuronGroup(1, "dv/dt = -v / (10 * ms) : 1", method=custom_euler)
        parameter_only = NeuronGroup(1, "v : 1")
        assert linear.state_updater.selected_method is None
        network = Network(linear, nonlinear, explicit, custom, parameter_only)
        for _ in range(2):
            network.run(0 * ms)
            assert linear.state_updater.selected_method == "exact"
            assert nonlinear.state_updater.selected_method == "euler"
            assert explicit.state_updater.selected_method == "heun"
            assert custom.state_updater.selected_method is custom_euler
            assert parameter_only.state_updater.selected_method is None
            assert tuple(linear.state_updater.method_choice) == ("exact", "euler", "heun")
    finally:
        prefs.codegen.target = previous
