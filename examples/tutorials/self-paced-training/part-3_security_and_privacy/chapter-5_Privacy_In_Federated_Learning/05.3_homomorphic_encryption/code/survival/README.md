# Federated survival analysis

Use the Collab API on CPU to add event and censoring counts, optionally under HE.

## Install

Use the [course environment](../../../../README.md) or install the dependencies in a virtual environment from this directory. Use Python 3.11–3.13 for TenSEAL. The notebook plot also uses Matplotlib.

```bash
python -m pip install -r requirements.txt
```

## Code Structure

[job.py](job.py) configures the recipe. [client.py](client.py) contains the data and estimator. [server.py](server.py) adds the counts.

## Data

Two sites each supply three weekly pairs of synthetic event and censoring counts.

## Client Code

`SurvivalSite` publishes `histogram` and `estimate`. Each site computes the curve locally after receiving the aggregate.

## Server-Side Workflow

`PoolCounts.run` waits for both contributions, adds the vectors and sends the total to both sites. The encrypted path uses a public context. The single-host demo provides no key isolation from local users with access to the process.

## Job Recipe Code

`CollabRecipe` connects the sites and aggregator. The encrypted run creates temporary HE contexts on the same simulator host, outside the job package.

## Run Job

```bash
python job.py
python job.py --encrypted
```

## Output

Both runs produce `[0.875, 0.5833, 0.3889]` in each site’s `simulate_job/curve.json`. The result folder is printed at completion.

## Export and Deploy

```bash
python job.py --encrypted --export --export-dir ./exported
```

Use the encrypted export under `exported/` for inspection. It omits the temporary TenSEAL contexts that `python job.py --encrypted` creates for the simulator. Running the package directly requires `SURVIVAL_CONTEXT_DIR` in each process. The server reads `server.tenseal` (public context) and each client reads `client.tenseal` (contains the secret key). Keep the client context off the server and out of the job package. For deployment, follow the [Kaplan–Meier example](../../../../../../../advanced/kaplan-meier-he).

## Next Steps

Open the [notebook](../../05.3.2_kaplan_meier_survival_analysis_with_he.ipynb) to inspect the result and try the lesson's variations.
