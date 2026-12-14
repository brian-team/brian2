Performance checklist
=====================

If a simulation is slower than you expect, go through the following list. The
first points concern Brian's settings, the later ones the model itself.

.. contents::
    :local:
    :depth: 1

Find out where the time is spent
--------------------------------
Run the simulation with ``profile=True`` and use `profiling_summary` to see which
objects take up most of the time (see :ref:`profiling`). Also check whether the time
is spent in the simulation itself or in its preparation: with the ``report='text'``
argument (see :ref:`progress_reporting`), the simulation starts when the first
message is displayed.

Use the right code generation target
------------------------------------
There is no single best choice for `codegen.target`:

* For short simulations, e.g. while developing a model, use ``'numpy'``. Compiling the
  code for the ``'cython'`` target can take much longer than the simulation itself.
* For long simulations, use ``'cython'`` or the C++ standalone mode (see below).
  Compiled code is stored on disk, so the compilation time only counts for the first
  run of a model.

By default, Brian uses ``'cython'`` if it is available, and ``'numpy'`` otherwise.
Install a C++ compiler (see :ref:`installation_cpp`) if you get a message that Brian
cannot use compiled code.

To avoid compiling the code that creates synapses, while still using compiled code for
the simulation, set the `codegen.synapse_connect_target` preference to ``'numpy'``.

Use C++ standalone mode
-----------------------
In runtime mode, the simulation loop runs in Python, which adds an overhead to every
time step. This overhead dominates for small networks. The :ref:`cpp_standalone` mode
does not have this overhead::

    set_device('cpp_standalone')

It does not support all features, e.g. it cannot be used with a `NetworkOperation`. To
repeat a simulation with different parameters, do not compile it again, see
:ref:`standalone_multiple_full_runs`. For big networks, you can also try
:ref:`multi-threading <openmp>`.

Keep optimisations switched on
------------------------------
* If you change `codegen.cpp.extra_compile_args` (or the variants for specific
  compilers), your value replaces the default arguments, including the flags that
  switch on optimisation (e.g. ``-O3``). Include them in your own list.
* Leave `codegen.loop_invariant_optimisations` switched on. Without it, terms that are
  the same for all neurons or synapses (e.g. ``exp(-dt/tau)``) are calculated again
  for each of them.

Make the model more efficient
-----------------------------
* Use :ref:`event-driven updates <event_driven_updates>` for synaptic variables where
  possible. Variables marked as ``(clock-driven)`` are updated for every synapse at
  every time step.
* Record only what you need: record a few neurons instead of using ``record=True``, or
  use a longer ``dt`` for the `StateMonitor` (see :ref:`recording_variables_continuously`).
* Replace a `NetworkOperation` by `~.Group.run_regularly` or by equations if possible,
  or use a longer ``dt`` for it.
* Use a `PoissonInput` instead of a `PoissonGroup` with `Synapses` if each neuron
  receives independent Poisson input (see :ref:`poisson_input_class`).
* If your model uses your own Python functions, provide an implementation for the
  target language or use the ``discard_units`` option (see :ref:`user_functions`).
* Use the longest ``dt`` that gives accurate results (see :ref:`time_steps`).

The message about slow settings
-------------------------------
If a simulation takes more than 30 seconds and uses settings that are known to make
simulations slow, Brian displays an ``INFO`` message that lists these settings. The
message is displayed once. To hide it, use::

    BrianLogger.suppress_name('slow_settings')
