.. _bec_terms_out:
.. index::
   single: bec_exp_train.out (output file)
   single: bec_des_train.out (output file)

``bec_exp_*.out`` and ``bec_des_*.out``
=======================================

The files ``bec_exp_train.out`` and ``bec_des_train.out`` are written by ``nep`` in prediction mode only when the keyword :ref:`output_bec_terms <kw_output_bec_terms>` is 1 (a :ref:`charge_transfer <kw_charge_transfer>` model with :term:`BEC` labels in ``train.xyz``).
As prediction mode writes no ``test`` outputs (also no ``bec_test.out``), there are no ``bec_exp_test.out`` and ``bec_des_test.out`` files either; to get them for a test set, run the prediction with that set as ``train.xyz``.

They contain the explicit term :math:`Z^\mathrm{exp}` and the descriptor term :math:`Z^\mathrm{des}` of the predicted BEC, with :math:`Z=Z^\mathrm{exp}+Z^\mathrm{des}` the predicted BEC of :ref:`bec_train.out <bec_out>` (definitions on the :ref:`output_bec_terms <kw_output_bec_terms>` page).

There are 9 columns, in units of e, with the array index :math:`3\beta+\alpha` for :math:`\partial P_\beta/\partial r_\alpha` (the order 11, 12, 13, 21, ... of the first 9 columns of ``bec_train.out``).
Each row corresponds to one atom, in the same order of atoms and structures as ``bec_train.out``.
There is no reference column (no target exists for a term).
The format is ``%.8g`` (8 significant digits; ``bec_train.out`` has ``%g``, 6 digits).
