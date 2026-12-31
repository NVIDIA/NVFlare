.. _federated_statistics:

Federated Statistics Overview
*****************************

Objective
=========
NVIDIA FLARE will provide built-in federated statistics operators (controllers and executors) that can generate global statistics based on local client side statistics.

At each client site, we could have one or more datasets (such as "train" and "test" datasets); each dataset may have many features. For each feature in the dataset, we will calculate the statistics and then combine them to produce global statistics for all the numeric features. The output would be complete statistics for all datasets in clients and global.

For numerical features, FedStats computes counts, sums, means, standard
deviations and histograms. When you select both sum and count, FedStats
uses them to calculate the mean. The site's privacy policy applies to
reported bounds such as ``min`` and ``max``.

Each client implements the selected methods of :class:`~nvflare.app_common.abstract.statistics_spec.Statistics`.

The result will be statistics for all features of all datasets at all sites as well as global aggregates. The result should be visualized via the visualization utility in the notebook.

Assumptions
-----------

Assume that clients will provide the following:

* target statistics such as count, histogram only
* local values for the requested statistics
* data sets and dataset features (feature name, data type)

.. note::

    Count is always required as we use count to enforce data privacy policy. We only support numerical features, not categorical features. The client can return all types of features but the non-numerical features will be removed.

Report precision
----------------

Set ``precision`` once on ``FedStatsRecipe`` or ``StatsJob`` to configure the server
controller and every client executor. The default is four decimal places.
For example, ``precision=2`` reports a mean of ``1.23456`` as ``1.23``.
Use ``precision=0`` for whole numbers. If you write job JSON by hand, set
the same ``precision`` in the controller and executor ``args``.

Clients round site means and quantiles. The server calculates global means
from sums and counts and global quantiles from the original digests.
Clients send standard deviations at full precision because hierarchical
variance uses their squares. The server rounds these values in the report.
Use site privacy filters to control which statistics leave a site.

Histogram edges
---------------

The controller sends the bin count and the configured or estimated global range.
For a finite range, the executor and server use the same function to compute the
float64 bin edges. To receive the executor's array, add the optional keyword
``*, bin_edges=None`` to your generator's
:meth:`~nvflare.app_common.abstract.statistics_spec.Statistics.histogram` method.
Use ``np.histogram(values, bins=bin_edges)`` for each batch so that the sample
dtype cannot change the boundaries.

Existing five-argument implementations still receive the bin count and range.
When calling a generator directly, you can compute the same array with
:func:`~nvflare.app_common.statistics.statistics_config_utils.get_histogram_edges`.
The standard controller checks the returned boundaries against the requested
grid before adding counts. The hierarchical controller checks that the sites'
grids agree with each other.

The DataFrame generator skips NaNs in counts, histograms and quantiles. A
site with only NaNs does not affect the global quantiles. The default
minimum-count filter withholds the histogram for an all-NaN feature at
that site. Both controllers ignore NaN bounds when estimating the range,
regardless of site order. If all sites report only NaNs, there are no
estimated bins.

If a feature can contain infinities, configure a finite range that covers
its finite samples. The DataFrame generator counts negative infinity in
the first bin and positive infinity in the last, extending the corresponding
outer edges. With one bin, both signs contribute to that bin. The default
privacy filter requires finite bounds. The bundled image generators exclude nonfinite pixels
when counting over a finite range.

Clients count samples and send histogram edges at full precision. The server
validates and aggregates the histograms before applying report precision.
For each feature, it rounds edges together across all datasets, sites and
aggregation levels, including Global. If rounding would collapse a bin or
close a gap anywhere, all histograms for that feature keep their original
edges. To reproduce the counts, use the original counting edges. A rounded
boundary can move a nearby value into the adjacent bin.

Examples
--------

We provide several examples to demonstrate how should the operators be used.

Tabular Examples
~~~~~~~~~~~~~~~~

The first example is to calculate the statistics for tabular data. The data can be loaded into Pandas DataFrames, the data can be cached in memory, and we can leverage DataFrame and Numpy to calculate the local statistics.

**Data frame statistics**

The job saves a JSON report in its workspace. Finite values and counts are
JSON numbers. JSON has no numeric literals for nonfinite values, so
``JsonStatsFileWriter`` writes them as the strings ``"-Infinity"``, ``"Infinity"``
and ``"NaN"``. This preserves the sign of an infinite histogram boundary.
The visualization utility reads these strings and older reports with numeric
infinities. In Python, use ``float(value)`` on a numeric field to read either form.

The notebook uses the visualization utility to display a pandas DataFrame.
This table shows the statistics for the "Age" feature at each site and in each dataset.

.. image:: ../resources/stats_df.png
    :height: 300px

You can compare global features and clients' feature statistics side-by-side for each dataset for all features.

Here is an example for histogram plots:

.. image:: ../resources/hist_plot.png
    :height: 300px

The main steps are:

    * provide server side configuration to specify target statistics and their configurations and output location
    * implement the local statistics generator (statistics_spec)
    * provide client side configuration to specify data input location
    * The detailed example instructions can be found in :github_nvflare_link:`Data frame statistics <examples/advanced/federated-statistics/df_stats/README.md>`

COVID 19 Radiology Image Examples
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The second example provided is an image histogram example. Different from the tabular data example, the image example show the following:

* The :github_nvflare_link:`client.py <examples/advanced/federated-statistics/image_stats/client.py>` only needs to calculate the count and histogram target statistics, then user only needs to provide the calculation count, failure_count and histogram functions. There is no need to implement other metrics functions (sum, mean,std_dev etc.) ( get_failure_count by default return 0 )
* For each site's dataset, there are several thousands of images, the local histogram is aggregate histogram of all the image histograms.
* The image files are large, we can't load everything in memory, then calculate the statistics. We will need to iterate through files for each calculation. For single feature, such as example. This is ok. If there are multiple features, such as multiple channels, reload image to memory for each channel to do histogram calculation is really wasteful.
* Unlike :github_nvflare_link:`Data frame statistics <examples/advanced/federated-statistics/df_stats/README.md>`, the histogram bin's global range is pre-defined by user [0, 256] where in Data frame statistics, besides "Age", all other features histogram global bin range is dynamically estimated based on local min/max values

Here some of the image histogram ( the underline image files have only 1 channel)

.. image:: ../resources/image_histogram.png
    :height: 300px

Monai Stats with Spleen CT Image example
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This example :github_nvflare_link:`Spleen CT Image Statistics <integration/monai/examples/spleen_ct_segmentation_local>` demonstrated few more details in federated statistics.

* instead of locally calculate the histogram on each image, this example shows how to get the local statistics from monai via the MONAI FLARE integration.
* to avoid the reloading the same image into memory for each feature. This example shows the one can use pre_run() method to load and cache the externally calculated statistics. The server side controller will pass the target metrics to pre_run method so it can be used to load the statistics.

Privacy Policy and Privacy Filters
----------------------------------

NVFLARE provide data privacy protection through privacy filters :ref:`privacy-management <site_policy_management>` Each site can have its own privacy policy.

Local privacy policy
~~~~~~~~~~~~~~~~~~~~

privacy.json provides local site specific privacy policy. The policy is likely setup by the company and implemented by organization admin for the project. For different type of scope or categories, there are might be type of policy.

Privacy configuration
~~~~~~~~~~~~~~~~~~~~~

The NVFLARE privacy configuration is consists of set of task data filters and task result filters:

* The task data filter applies before client executor executes
* The task results filter applies after client executor before it sends to server
* For both data filter and result filter, they are groups via scope

Each job will need to have privacy scope. If not specified, the default scope will be used. If default scope is not defined and job doesn't specify the privacy scope, the job deployment will fail, and job will not executed

Privacy Policy Instrumentation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

There are different ways to set privacy filter depending the use cases

Set Privacy Policy as researcher
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
You can specify the "task_result_filters" in config_fed_client.json to specify the privacy control. This is useful when you develop these filters.

Setup site privacy policy as org admin
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Once the company decides to instrument certain privacy policy independent of individual job, one can copy the local directory privacy.json content to clients' local privacy.json (merge not overwrite). In this example, since there is only one app, we can simply copy the private.json from local directory to ``site-1/local/privacy.json`` and ``site-2/local/privacy.json``.

We need to remove the same filters from the job definition in config_fed_client.json by simply set the "task_result_filters" to empty list to avoid **double filtering**

.. code-block::

    "task_result_filters": []

Job filter vs. filters in private.json
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Privacy filters are defined within a privacy scope. If a job's privacy scope is defined or has default scope, then the scope's filters (if any) are applied before the job-specified filters (if any). This rule is enforced during task execution time.

With such rules, if we have both task result filters and privacy scoped filters, we need to understand that the privacy filters will be applied first, then job filters.

Statistics Privacy Filters
^^^^^^^^^^^^^^^^^^^^^^^^^^

The :class:`StatisticsPrivacyFilter<nvflare.app_common.filters.statistics_privacy_filter.StatisticsPrivacyFilter>`
applies an ordered list of cleansers before a client sends its statistics to the server.
Set ``result_cleanser_ids`` to a nonempty list of registered
:class:`StatisticsPrivacyCleanser<nvflare.app_common.statistics.statistics_privacy_cleanser.StatisticsPrivacyCleanser>`
component IDs. Every ID must resolve. A missing, disabled or incorrectly typed component
blocks the result. To remove a cleanser from the policy, remove its ID from the list.

**MinCountCleanser**

For each dataset and feature, the cleanser subtracts ``failure_count`` from ``count``.
If the result is below ``min_count``, the client keeps the count, removes the other
statistics for that feature and marks the feature as withheld for global aggregation.
A feature with only a count stays withheld even if a later policy has a lower threshold.

**HistogramBinsCleanser**

The number of bins must be smaller than the rounded value of
``(count - failure_count) * max_bins_percent / 100``. Otherwise the cleanser removes
the histogram. Both count-based cleansers require finite counts with
``0 <= failure_count <= count`` to release statistics beyond the count itself.
Missing evidence for those statistics or an invalid count blocks the result.

**AddNoiseToMinMax**

When the server needs local bounds to determine a global histogram range, this cleanser
expands the bounds using a random fraction between ``min_noise_level`` and ``max_noise_level``.
For example, levels of 0.1 and 0.3 adjust nonzero bounds outward by 10% to 30% of their magnitude.

For a zero bound, the cleanser uses an absolute offset of ``0.001 * (1 + fraction)``,
negative for a minimum and positive for a maximum. This keeps zero bounds distinct from
zero at the default four decimal places. Coarser rounding can remove the offset.
A nonfinite minimum or maximum blocks the result. This adjustment alone provides no
formal differential privacy guarantee.

Explicit ``min`` and ``max`` requests use the same first-round bounds as the
histogram. A configured histogram ``range`` supplies those bounds regardless
of configuration order. Otherwise, the DataFrame generator estimates
them from finite samples. When no finite estimate exists, the site logs
and omits the missing bound. The sum still uses the original data.

For nullable floating-point columns, both missing values and arithmetic
NaNs are excluded from the minimum-count check and the histogram.
Infinities still count toward the threshold.

The standard controller shares a feature's range across datasets. The
hierarchical controller estimates each dataset's range separately.
Even a site without a local estimate can count infinities in the first
and last bins if another site supplies a range. Without a finite range,
the histogram has no bins. Set a finite ``range`` to count a feature
containing only infinities. The histogram uses the configured range
even when the privacy filter adds noise to the reported bounds.

The absolute offset can dominate a narrow feature range. For example, if values
span ``[0, 2e-6]``, noise levels of 0.1 to 0.3 move the minimum to between
``-0.0013`` and ``-0.0011``. With ten equal-width bins, all values then fall
in the last bin. If your domain has known, approved bounds, set the feature's
histogram ``range`` explicitly so all sites use those bounds.


How it works
------------

Some of the local statistics (such as count, failure count, sum etc.) can be calculated with one round; while others statistics such as stddev, histogram ( if the global bin range is not specified) will need to two round of calculations. We design a workflow to essentially issue three round of trip to client

* pre_run() -- controller send clients the target metrics information
* 1st statistics task -- controller send clients 1st set of target metrics as well as local max/min if the global min/max estimation is needed
* 2nd statistics task -- based on the aggregated global statistics, we do the 2nd round, we calculate the VAR (with global mean) and histogram based on the global rnage (or estimated global range)

Statistics
----------

Federated statistics includes numerical statistics measures for:

* count
* mean
* sum
* std_dev
* histogram
* quantile

If you explicitly request ``min`` or ``max``, the report uses the available bounds described under **AddNoiseToMinMax**.

Quantiles
~~~~~~~~~

Quantile statistics refers to statistical measures that divide a probability distribution or dataset into intervals with equal probabilities or proportions. Quantiles help summarize the distribution of data by providing key points that indicate how values are spread.

Key Quantiles:

* Median (50th percentile): The middle value of a dataset, dividing it into two equal halves
* Quartiles (25th, 50th, 75th percentiles): Divide the data into four equal parts
* Deciles (10th, 20th, ..., 90th percentiles): Divide the data into ten equal parts
* Percentiles (1st, 2nd, ..., 99th): Divide the data into 100 equal parts

Usage of Quantiles:

* Descriptive Statistics: Summarizes the spread of data
* Outlier Detection: Helps identify extreme values
* Machine Learning: Used in feature engineering, normalization, and decision tree algorithms
* Risk Analysis: Used in finance (e.g., Value at Risk, VaR)

Implementation Details:

To calculate federated quantiles, we use the fastdigest package, which satisfies the following constraints:

* Works in distributed systems
* Does not copy the original data (avoiding privacy leaks)
* Avoids transmitting large amounts of data
* No system-level dependency

Pin ``fastdigest`` to ``0.4.0``:

.. code-block:: text

    pip install fastdigest==0.4.0

Newer ``fastdigest`` releases changed the TDigest API and are planned to be adopted in a later branch.

The tdigest algorithm only carries the cluster coordinates, initially each data point is in its own cluster. By default, we compress with max_bin = sqrt(datasize) to compress the coordinates, so the data won't leak. You can always override max_bins if you prefer more or less compression.

For detailed implementation instructions and configuration examples, please refer to the :github_nvflare_link:`Federated Statistics README <examples/advanced/federated-statistics/README.md>`.

Privacy Considerations:

* The quantile calculation uses the tdigest algorithm which only carries cluster coordinates
* Data compression is applied by default (max_bin = sqrt(datasize))
* The original data is never transmitted or exposed
* The implementation works within the existing privacy filter framework

Summary
-------
We provided federated statistics operators that can easily aggregate and visualize the local statistics for different data site and features.
We hope this feature will make it easier to perform federated data analysis. For more details, please look at :github_nvflare_link:`Federated Statistics (Github) <examples/advanced/federated-statistics/README.md>`

