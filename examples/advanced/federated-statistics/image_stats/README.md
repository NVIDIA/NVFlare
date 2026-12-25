# Calculate image histograms with NVIDIA FLARE

Use the Recipe API to count image files and aggregate pixel intensity
histograms across simulated sites. This example uses MONAI and downloads
chest X-rays from Kaggle. You can also use the [notebook](image_stats.ipynb).

## Install

Create and activate a virtual environment. To download the example with
NVFLARE 2.10, run

```bash
python -m pip install "nvflare~=2.10.0rc0"
nvflare examples get stats-image
cd stats-image
```

In a source checkout, the example directory is
`examples/advanced/federated-statistics/image_stats`.
Install the [requirements](requirements.txt) from the example directory.

```bash
python -m pip install -r requirements.txt
```

## Code Structure

- [download_data.py](download_data.py) downloads the dataset.
- [prepare_data.py](prepare_data.py) creates each site's image list.
- [client.py](client.py) computes local image statistics.
- [job.py](job.py) configures and runs the federated statistics recipe.

## Data

The example uses the ["COVID-19 Radiography Database"](https://www.kaggle.com/tawsifurrahman/covid19-radiography-database).
Each PNG image class represents one simulated site. The four classes are `COVID`, `Lung_Opacity`, `Normal`, and `Viral Pneumonia`.

## Client Code

[ImageStatistics](client.py) loads the site's image list with MONAI. Its
`count` is the number of files. The intensity histogram counts pixels from
readable images. Add `"failure_count": {}` to the recipe's
`statistic_configs` to include unreadable file counts in the report.

The executor passes a float64 array to `histogram(..., *, bin_edges=None)`.
Use that same array for every image, even when their pixel types differ.
A direct call without `bin_edges` uses the SDK's shared edge generator.

```python
if bin_edges is None:
    bin_edges = get_histogram_edges(num_of_bins, (global_min_value, global_max_value))
else:
    bin_edges = validate_histogram_edges(bin_edges, num_of_bins)
```

Inside the image loop, [client.py](client.py) counts on those boundaries.

```python
curr_histogram, _ = np.histogram(img, bins=bin_edges)
histogram += curr_histogram
```

## Job Recipe Code

[The FedStats recipe](job.py) requests 20 bins over the range 0 to 256.
The controller checks the returned boundaries before adding pixel counts.

```python
statistic_configs = {"count": {}, "histogram": {"*": {"bins": 20, "range": [0, 256]}}}
```

The recipe keeps the default privacy filters. With the default 10% bin
limit, a site needs at least 206 readable images to release 20 bins.

## Prepare Data

First, download and extract to `/tmp/nvflare/image_stats/data/`.

```
python download_data.py
```

Create one file list for each of the four sites.

```bash
python prepare_data.py
```

## Run Job

Run all four sites prepared above. Without `--n_clients`, the example runs three.

```bash
python job.py --n_clients 4
```

## Output

The server writes the site and global statistics to the following JSON file.

```
/tmp/nvflare/simulation/stats_image/server/simulate_job/statistics/image_statistics.json
```

## Next Steps

Open the visualization notebook with the new report.

```bash
cp /tmp/nvflare/simulation/stats_image/server/simulate_job/statistics/image_statistics.json demo/.
cd demo
jupyter notebook visualization.ipynb
```

The plot compares the site and global histograms.

![compare all sites' histograms](figs/image_histogram.png)
