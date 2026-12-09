.. _kw_lambda_z_dev:
.. index::
   single: lambda_z_dev (keyword in nep.in)

:attr:`lambda_z_dev`
====================

This keyword sets the weight :math:`\lambda_{z,\mathrm{dev}}` of an additional loss term for the **deviation of the Born effective charge** from its mean over the atoms of the same element.
It complements the term of :ref:`lambda_z <kw_lambda_z>`, which is dominated by the mean charge of each element, by a term that is sensitive to the differences between atoms of one element within a structure.

Syntax
------

::

  lambda_z_dev <weight>

Parameters
----------

Here, :attr:`<weight>` represents :math:`\lambda_{z,\mathrm{dev}}`, which must satisfy :math:`\lambda_{z,\mathrm{dev}} \geq 0` and defaults to 0 (term off).

For a structure with BEC labels and each element :math:`t` that has at least two atoms in the structure, the mean :math:`\langle \boldsymbol{Z} \rangle_t` of the 9 components over the atoms of that element in that structure is subtracted from both the predicted and the target BEC, :math:`\delta \boldsymbol{Z}_i = \boldsymbol{Z}_i - \langle \boldsymbol{Z} \rangle_t`.
The loss term is :math:`\lambda_{z,\mathrm{dev}}` times the RMSE of :math:`\delta \boldsymbol{Z}^\mathrm{NEP}_i - \delta \boldsymbol{Z}^\mathrm{tar}_i`, with the same normalization as the BEC term of :attr:`lambda_z`: the squared error of a structure is divided by its number of atoms, each structure with BEC labels counts 9 components, and the square root is taken.
An element with a single atom in a structure contributes nothing.
The acoustic sum rule is not applied.

This keyword is only relevant for the qNEP models (``qnep1``, ``qnep2``, ``qnep3`` and the combined charge-vdW model).
It is an input error for other models, for a negative weight, for a wrong number of parameters, and for a nonzero weight when no structure carries the :attr:`bec` property.

Output
------

If the weight is positive, the columns ``rmse_z_dev_train`` and ``rmse_z_dev_test`` are appended at the end of :ref:`loss.out <loss_out>` (and the screen output).
They are the RMSE without the weight, which is added to :attr:`total` multiplied by :math:`\lambda_{z,\mathrm{dev}}`.
Without this keyword (or with weight 0), the output is unchanged.

Examples
--------

::

  lambda_z_dev 1.0

Notes
-----

The term is evaluated from the forward BEC only (no gradients are needed).
There is no guarantee that it improves a given model; whether it helps depends on the origin of the error in the BEC.
