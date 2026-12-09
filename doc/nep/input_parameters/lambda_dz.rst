.. _kw_lambda_dz:
.. index::
   single: lambda_dz (keyword in nep.in)

:attr:`lambda_dz`
=================

This keyword sets the weight :math:`\lambda_{dz}` of an additional loss term for the **difference of the Born effective charge between the two structures of a pair**, for example two structures in which the atoms are displaced by :math:`+\delta` and :math:`-\delta` from a reference geometry.
The difference of the BEC is small (a few hundredths of an elementary charge per component), so the term needs a large weight to matter, which is allowed.

Syntax
------

::

  lambda_dz <weight>

Parameters
----------

Here, :attr:`<weight>` represents :math:`\lambda_{dz}`, which must satisfy :math:`\lambda_{dz} \geq 0` and defaults to 0 (term off).

Marking the pairs
^^^^^^^^^^^^^^^^^

The pairs are given in the comment (second) line of ``train.xyz`` and ``test.xyz`` by two fields, which are read only when :math:`\lambda_{dz} > 0` and are ignored otherwise::

  bec_pair=<id> bec_pair_sign=+
  bec_pair_sign=-

* :attr:`bec_pair=<id>` is an arbitrary word that is shared by the two structures of a pair.
* :attr:`bec_pair_sign=+` marks one structure of the pair and :attr:`bec_pair_sign=-` the other.

A pair consists of exactly one ``+`` and one ``-`` structure in the same file, with the same number of atoms and the same types in the same order, and both structures must carry the :attr:`bec` property.
Structures without the two fields do not take part in the term.
A pair must lie in one file: an :attr:`<id>` that occurs in both ``train.xyz`` and ``test.xyz`` is an input error.

Definition
^^^^^^^^^^

For each structure, the acoustic sum rule is applied to the BEC, :math:`\tilde{\boldsymbol{Z}}_i = \boldsymbol{Z}_i - \frac{1}{N}\sum_j \boldsymbol{Z}_j` (for each of the 9 components, with :math:`N` the number of atoms of the structure), for the predicted and the target values alike.
The difference of a pair is

.. math::

   \Delta \boldsymbol{Z}_i = \frac{1}{2}\left[\tilde{\boldsymbol{Z}}_i(+) - \tilde{\boldsymbol{Z}}_i(-)\right].

The loss term is :math:`\lambda_{dz}` times the RMSE of :math:`\Delta \boldsymbol{Z}^\mathrm{NEP}_i - \Delta \boldsymbol{Z}^\mathrm{tar}_i`, with the same normalization as the BEC term of :attr:`lambda_z`: the squared error of a pair, summed over the atoms and the 9 components, is divided by the number of atoms, each pair counts 9 components, and the square root is taken.
There is no relative-error variant.
Exchanging the signs of a pair flips :math:`\Delta \boldsymbol{Z}` for the prediction and the target and leaves the loss unchanged.

Batches
^^^^^^^

When the training set is split into several batches (see :ref:`batch <kw_batch>`), the two structures of a pair are always placed in the same batch.
The batches can then differ in size, and a batch can exceed the requested size (a warning is printed).
The energy-based ordering of the structures into batches is otherwise kept for the unpaired structures.

Restrictions
^^^^^^^^^^^^

This keyword is only relevant for the qNEP models (``qnep1``, ``qnep2``, ``qnep3`` and the combined charge-vdW model).
It is an input error for other models, for a negative or non-finite weight, for a wrong number of parameters, together with :ref:`lambda_d <kw_lambda_d>` > 0, when the training data contain no pair, when a mark occurs on a structure without the :attr:`bec` property, and for a pair that is incomplete, has a repeated sign or more than two structures, or whose structures differ in the number of atoms or the types.
The error messages name the file and the line.

Output
------

If the weight is positive, the columns ``rmse_dz_train`` and ``rmse_dz_test`` are appended at the end of :ref:`loss.out <loss_out>` (after those of :ref:`lambda_z_dev <kw_lambda_z_dev>`, and in the screen output as ``dZ-Train`` and ``dZ-Test``).
They are the RMSE without the weight, which is added to :attr:`total` multiplied by :math:`\lambda_{dz}`.
Like the other training columns, ``rmse_dz_train`` covers the training batch that is reported at that generation, not the whole training set; ``rmse_dz_test`` covers the whole test set.
A batch that contains no marked pair contributes zero to this term, and its ``rmse_dz_train`` is printed as 0; a zero is therefore not necessarily a perfect fit when there are fewer pairs than batches.
Without this keyword (or with weight 0), the output is unchanged.

Examples
--------

::

  lambda_dz 50.0

with, in ``train.xyz``, a pair of structures of 64 atoms each, displaced by :math:`\pm\delta` from a reference geometry (the other fields of the comment lines are shortened)::

  64
  Lattice="..." energy=... Properties=species:S:1:pos:R:3:force:R:3:bec:R:9 bec_pair=ptfe_17 bec_pair_sign=+
  ...
  64
  Lattice="..." energy=... Properties=species:S:1:pos:R:3:force:R:3:bec:R:9 bec_pair=ptfe_17 bec_pair_sign=-
  ...

Notes
-----

The term is evaluated from the forward BEC only (no gradients are needed).
There is no guarantee that it improves a given model.
