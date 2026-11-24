"""lbg_core: Python front end of the Rust Lady-Bandit-Guard simulator.

The physics and control (HCW dynamics, Bandit MPC + ECBF, the Guard
policies) run in Rust (``crates/lbg-moc``, ``crates/lbg-policies``) through
the ``lbg`` extension module. This package keeps the original Python API:

  - :func:`lbg_core.simulate.simulate`, :class:`~lbg_core.simulate.Params`
  - :mod:`lbg_core.dynamics`    -- HCW matrices (Rust)
  - :mod:`lbg_core.cbf`         -- ECBF projection (Rust)
  - :mod:`lbg_core.run_cache`   -- run_id-keyed trajectory cache
  - :mod:`lbg_core.playbook_memory` -- persistent winning-config store

Guard policies available by name: ``lbg.MOC_GUARD_POLICIES``.
"""
