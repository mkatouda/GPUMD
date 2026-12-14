.. _kw_output_bec_terms:
.. index::
   single: output_bec_terms (keyword in nep.in)

:attr:`output_bec_terms`
========================

This keyword makes ``nep`` in prediction mode write the Born effective charge (:term:`BEC`) of a :ref:`charge_transfer <kw_charge_transfer>` model split into two terms, to find out where an under- or over-estimated component of the BEC comes from.
It is a diagnostic only; it does not change the model or any other output.

Syntax
------

::

  output_bec_terms <flag>

Parameters
----------

:attr:`<flag>` is 0 (default, off) or 1 (write the term files).

The BEC of a :ref:`charge_transfer <kw_charge_transfer>` model is :math:`Z_{k,\alpha\beta}=\sqrt{\epsilon_\infty}\,\partial P_\beta/\partial r_{k,\alpha}` with :math:`\mathbf{P}=\sum_a h_a\mathbf{V}_a`, where :math:`h_a` is the charge-node output of the network of atom :math:`a` and :math:`\mathbf{V}_a=\sum_b\phi_{ab}(r_{ab})\,(\mathbf{r}_a-\mathbf{r}_b)` depends only on the pair function :math:`\phi` and the pair vectors (see :ref:`the theory page <qnep_charge_transfer_theory>`).
The derivative has two terms, both including the factor :math:`\sqrt{\epsilon_\infty}` that is part of the reported BEC:

* the **explicit term** :math:`Z^\mathrm{exp}_{k,\alpha\beta}=\sqrt{\epsilon_\infty}\sum_a h_a\,\partial V_{a,\beta}/\partial r_{k,\alpha}`, the derivative with the network outputs :math:`h_a` held fixed (the pair function and the pair vectors are differentiated);
* the **descriptor term** :math:`Z^\mathrm{des}_{k,\alpha\beta}=\sqrt{\epsilon_\infty}\sum_a(\partial h_a/\partial r_{k,\alpha})\,V_{a,\beta}`, which comes from the position dependence of :math:`h_a` through the descriptors.

Their sum is the BEC of :ref:`bec_train.out <bec_out>`, :math:`Z=Z^\mathrm{exp}+Z^\mathrm{des}`.
For each structure, the sum over the atoms of each term separately is zero up to floating-point rounding (both terms are invariant under a rigid translation of the structure).

Requirements
------------

It is an input error (the message names the keyword) if the flag is not 0 or 1, if the number of parameters is not 1, if the keyword is repeated, or if the run is not a prediction run (:ref:`prediction <kw_prediction>` 1), the model is not a :ref:`charge_transfer <kw_charge_transfer>` model (``qnep2`` or ``qnep3`` with ``charge_transfer``), or the structures of ``train.xyz`` carry no :attr:`bec` property (``nep`` computes the BEC only when BEC labels are present).

Output
------

With flag 1, the files :ref:`bec_exp_train.out and bec_des_train.out <bec_terms_out>` are written next to ``bec_train.out``.
Without the keyword (or with 0) nothing changes.
With the keyword, ``bec_train.out`` and all other outputs are the same as without it; the total BEC is not recomputed.

Examples
--------

::

  prediction 1
  output_bec_terms 1

Notes
-----

The explicit term is taken from the explicit-term kernel of the BEC computation, and the descriptor term is the total minus the explicit term, so the descriptor term carries the float rounding of that difference (about :math:`10^{-7}` relative to the total).
The two term files are written with ``%.8g`` (8 significant digits), whereas ``bec_train.out`` keeps ``%g`` (6 digits); the sum of the printed terms therefore equals the printed BEC to the 6-digit precision of ``bec_train.out`` (about :math:`5\times10^{-6}` relative to the BEC, i.e. up to about :math:`5\times10^{-6}` e absolute for :math:`|Z|\approx 1`), and to about :math:`10^{-7}` e in the terms themselves.
The decomposition has no guarantee of showing the cause of an error of a given model.
