.. _kw_bec_model:
.. index::
   single: bec_model (keyword in run.in)

``bec_model``
=============

This keyword takes the Born effective charge (:term:`BEC`) used by :ref:`add_efield <kw_add_efield>` (``bec`` mode), :ref:`compute_dpdt <kw_compute_dpdt>`, and the ``bec`` property of :ref:`dump_xyz <kw_dump_xyz>` and :ref:`dump_netcdf <kw_dump_netcdf>` from one or more separate qNEP models, instead of from the model given by :ref:`potential <kw_potential>`.
The motion (energy, forces, virial, and all thermodynamic quantities) is still computed from the ``potential`` model only.
This allows, for example, a plain NEP model for the forces and a qNEP model trained only on BEC for the electric-field force and the dipole current.

Syntax
------

::

  bec_model <file_1> [<file_2> ...]

Parameters
----------

* Each ``file_i`` is a ``nep.txt`` file of ``model qnep2`` or ``model qnep3`` with the :ref:`charge_transfer <kw_charge_transfer>` field.
* When several files are given, the BEC used is the arithmetic mean of the BEC reported by the models, per atom and per component,

  .. math::

     \bar Z_{k,\alpha\beta}=\frac{1}{M}\sum_{m=1}^{M}Z^{(m)}_{k,\alpha\beta},

  where each :math:`Z^{(m)}` includes the :math:`\sqrt{\epsilon_\infty}` factor of its own model (the definition of the BEC reported by ``gpumd`` and ``nep``).
  The component index ``3*beta+alpha`` is unchanged.
  The electric-field force is :math:`F_{k,\alpha}=\sum_\beta\bar Z_{k,\alpha\beta}E_\beta`, and the current is :math:`\mathrm{d}P_\alpha/\mathrm{d}t=\sum_k\sum_\beta\bar Z_{k,\beta\alpha}v_{k,\beta}`, with the contractions of the existing keywords.
* The models are summed in the order given on the line.
* Units: :math:`Z` in units of the elementary charge e, the electric field in V/Å, forces in eV/Å, and :math:`\mathrm{d}P/\mathrm{d}t` in e Å/fs.
* If the models have different :math:`\sqrt{\epsilon_\infty}` factors, the mean is a mixed quantity (the factor of each model is part of its reported BEC and is not removed before averaging).

Rules
-----

* The keyword must appear after ``potential``, before the first ``run``, and before the actions that use the BEC (``add_efield ... bec``, ``compute_dpdt``, ``dump_xyz``/``dump_netcdf`` with ``bec``), and only once.
  A ``bec_model`` line after such an action is an input error (also when the ``potential`` model is a qNEP).
  It is an input error to give no file, an unreadable file, or to repeat the keyword.
* The ``potential`` model can be any model accepted by ``potential`` (a plain NEP or a qNEP, for example).
  The ``bec_model`` models need not share its cutoffs; each keeps its own neighbor lists.
* The list of atom types (``type N sym1 sym2 ...`` in ``nep.txt``) of every ``bec_model`` file must equal that of the ``potential`` model.
  For a ``potential`` that is not a NEP-type model, the types are compared with the atomic symbols of ``model.xyz``.
  A ``bec_model`` file is not reduced to the active species of the run (the compaction that is applied to a ``potential`` file with more species than ``model.xyz`` contains), so a ``potential`` that has been reduced is refused when the ``bec_model`` file lists the full set of species.
  Use ``bec_model`` files that have exactly the species of the run.
* A model that is not ``qnep2``/``qnep3`` with ``charge_transfer``, a non-periodic direction, and :ref:`multi_replica <kw_multi_replica>` are refused with an error that names ``bec_model``.
* The energy, forces, virial, and long-range (Ewald/PPPM) results of the ``bec_model`` models are never used: a ``bec_model`` model computes only its BEC (descriptors, charges, and the BEC kernels) and does not use the ``dftd3`` and ``dftd2`` lines of ``run.in``.
  The format of a ``kspace`` line is still checked when the ``bec_model`` models are read, but no Ewald or PPPM calculation is done for them.
  They are not entries of the list of potentials of ``potential`` and are not affected by the mode of multiple potentials.
* :ref:`add_efield <kw_add_efield>` in ``charge`` mode is not affected: it keeps using the charges of the ``potential`` model (or those of ``model.xyz``).
* The BEC models are evaluated at every force evaluation, so their cost is paid at every step, also when only ``dump_xyz`` or ``compute_dpdt`` with a long interval needs the BEC. Skipping the steps that do not need the BEC is left as a later optimisation.
* When the ``potential`` model is itself a qNEP whose BEC is needed by an action, its own BEC is also computed at every step (a duplicated cost; the result is not used).
* The ``neighbor.out`` file reports the number of force calls as the step, because the counter is shared by all qNEP models of the run.
* The current :math:`\mathrm{d}P/\mathrm{d}t=\sum_k\bar Z_k^{T}v_k` is the current of the pair-form polarization: it contains no charge transport across the periodic boundary.
* The field term :math:`-\mathbf{E}\cdot\partial\bar{\mathbf{P}}/\partial\varepsilon` is not part of the virial, so the field force is meant for NVE and NVT runs; variable-cell runs (NPT, deform) with a field are not examined.
* Not verified: path-integral molecular dynamics (the BEC models would be evaluated for every bead), and HIP builds.

Examples
--------

A plain NEP for the motion and the mean BEC of two qNEP models for the field and the current::

   potential m2c_nep.txt
   bec_model c_s1_nep.txt c_s2_nep.txt
   dftd3 pbe 15 12 zero
   velocity 300
   time_step 0.5
   ensemble nve
   add_efield 0 0 0.01 0 0 bec
   compute_dpdt 1
   dump_xyz 10 velocity.xyz velocity bec
   run 100000

Here the D3 correction acts on ``m2c_nep.txt`` only.

Notes
-----

The charge-transfer BEC is the exact gradient of the polarization-like quantity :math:`\mathbf{P}` of each model, so the mean BEC is the gradient of the mean :math:`\mathbf{P}`.
If the force model is another model, the field force is not the gradient of :math:`\mathbf{E}\cdot\mathbf{P}` of the force model; see :ref:`qnep_charge_transfer_theory`.
