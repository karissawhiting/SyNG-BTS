Preprocessing for Non-Count Data
================================

By default SyNG-BTS assumes count data: it applies ``log2(x + 1)`` before
training and ``2^x - 1`` to the generated samples (``apply_log=True``).
Features that are signed, heavily skewed, or on very different scales (for
example MRI radiomic features) need a different treatment.  The optional
``preprocessing`` argument of :func:`~syng_bts.generate`,
:func:`~syng_bts.pilot_study` and :func:`~syng_bts.transfer` covers this
case.  Without it, behaviour is unchanged.

.. contents:: Table of Contents
   :local:
   :depth: 2

Quick Example
-------------

.. code-block:: python

   from syng_bts import pilot_study

   # features: numeric DataFrame (sample IDs as index, no missing values)
   # groups:   binary condition, passed separately
   result = pilot_study(
       data=features,
       groups=groups,
       pilot_size=[100, 150, 200],
       n_draws=30,
       model="CVAE1-0.5",
       CVAE_output_activation="linear",
       preprocessing={
           "yeo_johnson": "all",
           "zscore": True,
           "nonnegative": nonnegative_columns,
           "inverse": {"clip_mode": "bounds", "bound_factor": 2.0},
       },
   )

   run = result.runs[(100, 1)]
   run.generated_data              # raw feature scale
   run.generated_data_transformed  # model space (Yeo-Johnson + z-score)
   run.clip_summary                # values clipped before the inverse

Configuration
-------------

``preprocessing`` is a dict (or a :class:`~syng_bts.preprocessing.PreprocessConfig`).
Every key is optional; unknown keys raise ``ValueError``.

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Key
     - Default
     - Meaning
   * - ``log2``
     - ``False``
     - Apply ``log2(x + 1)`` first.  Requires non-negative data.
   * - ``yeo_johnson``
     - ``False``
     - ``"all"``: Yeo-Johnson on every feature. ``"selected"``: only on
       features whose skewness exceeds ``skewness_threshold``.
       ``False``: none.  Lambdas are fitted by maximum likelihood
       (``sklearn.preprocessing.PowerTransformer``).
   * - ``skewness_threshold``
     - ``1.0``
     - Threshold for ``"selected"``.
   * - ``zscore``
     - ``False``
     - Centre and scale each feature (population standard deviation,
       ``ddof=0``; constant features keep a scale of 1).
   * - ``nonnegative``
     - ``[]``
     - Columns that must stay ``>= 0`` on the raw scale.  The caller
       decides which columns these are; listing a column that contains
       negative values raises.  Generated values of these columns are
       clamped, in model space, at the image of raw 0.
   * - ``inverse.clip_mode``
     - ``"bounds"``
     - How values are clipped before the inverse transform (below).
   * - ``inverse.bound_factor``
     - ``2.0``
     - Multiple of the observed range used by ``"bounds"``.

The transforms are applied in the order log2, Yeo-Johnson, z-score.

``apply_log`` and ``preprocessing``
-----------------------------------

``apply_log`` defaults to ``None``.  Without ``preprocessing`` this still
means ``True``.  With ``preprocessing``, log2 is controlled by its
``"log2"`` key; if the key is absent, an explicit ``apply_log=True`` turns
it on.  An explicit ``apply_log`` that contradicts ``"log2"`` raises.  In
preprocessing runs ``metadata["apply_log"]`` is ``False`` (the legacy
``inverse_log2`` is not applied); the log2 setting is recorded in
``metadata["preprocessing"]``.

Where Parameters Are Fitted
---------------------------

- :func:`~syng_bts.generate`: on the full input data.
- :func:`~syng_bts.pilot_study`: **once on the full input data, before any
  pilot draw**.  Every draw is trained in the same model space and its
  generated data can be compared directly with
  ``PilotResult.original_data_transformed``.  The preprocessing therefore
  uses information from the whole cohort, not only from the pilot rows.
- :func:`~syng_bts.transfer`: separately on the source and on the target
  data.

Missing Values
--------------

Preprocessing requires finite values: fitting the preprocessor raises
``ValueError`` on NaN or infinite values.  Impute them, or remove the
affected rows or columns, before calling SyNG-BTS.

Inverse Transform and Clipping
------------------------------

Generated model-space values are mapped back as follows:

1. non-negative features are clamped at the model-space image of raw 0;
2. the z-score is undone;
3. values are clipped (in Yeo-Johnson, log2 or raw space, where the limits
   are exact);
4. the inverse Yeo-Johnson and ``2^x - 1`` are applied.

The inverse Yeo-Johnson transform is only finite on part of the real line:
for ``lambda < 0`` the transformed value must stay below ``-1/lambda``, for
``lambda > 2`` above ``1/(2 - lambda)``.  Clipping keeps values strictly
inside these asymptotes.

``"bounds"`` (default)
   Clip to ``bound_factor`` times the observed range, extended away from
   zero: ``lo = min(0, f * raw_min)``, ``hi = max(0, f * raw_max)``, with
   ``lo = 0`` for non-negative features.  The bounds are mapped into the
   transformed space, intersected with the invertibility limits, and the
   result is clipped to the raw bounds once more (the inverse is
   ill-conditioned near the asymptote).
``"invertible"``
   Only clip non-negative features at 0 and keep values inside the
   invertibility limits.  This can produce extreme raw values.

``clip_summary`` lists, per feature, how many generated values were clipped
low or high and how many were still non-finite after the inverse.

Outputs
-------

Preprocessing runs add these fields to :class:`~syng_bts.SyngResult`:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Attribute
     - Content
   * - ``generated_data``
     - Generated samples on the raw scale (clipped inverse).
   * - ``generated_data_transformed``
     - The same samples in model space, after clamping non-negative features.
   * - ``original_data_transformed``
     - ``original_data`` in model space.
   * - ``clip_summary``
     - Clip counts per feature.
   * - ``preprocessor``
     - The fitted :class:`~syng_bts.preprocessing.FeaturePreprocessor`.
       ``preprocessor.params`` has one row per feature: ``feature``,
       ``yeo_johnson_lambda`` (NaN when not applied), ``zscore_mean``,
       ``zscore_std``, ``nonnegative``, ``model_space_min`` (image of raw
       0 for non-negative features), ``raw_min``, ``raw_max``.

:meth:`~syng_bts.SyngResult.save` writes them as
``*_generated_transformed.csv``, ``*_original_transformed.csv``,
``*_clip_summary.csv`` and ``*_preprocess_params.csv``;
:meth:`~syng_bts.SyngResult.load` reads them back and rebuilds the
preprocessor, so :meth:`~syng_bts.SyngResult.generate_new_samples` still
returns raw-scale data.  :class:`~syng_bts.PilotResult` additionally carries
``original_data_transformed`` and ``preprocessor`` for the full data and
saves them once at the top level.

.. note::

   The model-space outputs (``generated_data_transformed``,
   ``original_data_transformed``) are exposed because downstream
   evaluation currently compares real and generated data in model space.
   They may be hidden from the default outputs in a later release, with
   ``generated_data`` (raw scale) remaining the primary result.

Choosing the Model
------------------

z-scored data are negative for roughly half of the values.  The decoders
of AE and VAE and the generators of GAN, WGAN and WGANGP end in a ReLU and
cannot produce negative values; SyNG-BTS warns when such a model is trained
on data with negative values.

.. important::

   Only **CVAE** has been adapted for this use case so far.  Pass
   ``CVAE_output_activation="linear"`` so that its decoder ends in a linear
   layer.  The option is stored in ``arch_params`` and restored on load;
   requesting ``"linear"`` for any other model raises ``ValueError``.
   Other model families are left unchanged.

Using the Preprocessor Directly
-------------------------------

.. code-block:: python

   from syng_bts.preprocessing import FeaturePreprocessor

   prep = FeaturePreprocessor({"yeo_johnson": "all", "zscore": True}).fit(df)
   z = prep.transform(df)
   raw, clip_summary = prep.inverse_transform(prep.clamp_nonnegative(z))

   # Rebuild from saved parameters
   params = FeaturePreprocessor.read_params_csv("run_preprocess_params.csv")
   prep2 = FeaturePreprocessor.from_params(prep.config.to_dict(), params)
