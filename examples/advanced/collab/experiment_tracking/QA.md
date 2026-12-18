# Manual QA for Collab experiment tracking

Use the [example environment](README.md#install) and run from its folder.
Use a fresh workspace so a previous run cannot supply a missing point.
Record the revision, package versions, run paths and any receiver errors.

```bash
export NVFLARE_SIMULATOR_WORKSPACE_ROOT="$(mktemp -d)"
unset WANDB_DIR
export MLFLOW_DISABLE_TELEMETRY=true
python -m pip show tensorboard mlflow wandb protobuf
python job.py
python job.py --tracker mlflow
python job.py --tracker wandb
```

The simulator may print a workspace override warning. These runs use local
TensorBoard events, job-local SQLite and offline W&B. No login or sync is needed.

## Check the saved values

Expect three series, six points each, with exactly one point per step in each
series. Compare the raw values with smoothing off. Allow for rounding in the
display. A completed job alone does not confirm delivery.

| Step | `site-1` train/loss | `site-2` train/loss | `simulator_server` federated/mean_loss |
| ---: | ---: | ---: | ---: |
| 0 | 1 | 25 | 13 |
| 1 | 0.25 | 12.25 | 6.25 |
| 2 | 1.5625 | 7.5625 | 4.5625 |
| 3 | 2.640625 | 5.640625 | 4.140625 |
| 4 | 3.28515625 | 4.78515625 | 4.03515625 |
| 5 | 3.6337890625 | 4.3837890625 | 4.0087890625 |

The first row checks step zero and site attribution. The last row checks
flushing at shutdown. The server mean must equal the average of the two
losses in each row. There should be no curve for the returned prediction.

### TensorBoard

Start the printed command, open the local URL and choose **Scalars**. Use
**Step** as the horizontal axis. Set **Smoothing** to 0 and clear **Ignore
outliers in chart scaling** so the initial losses are visible. Select both
sites for `train/loss` and `simulator_server` for `federated/mean_loss`.
For exact counts, inspect the
event files from a second terminal with the same workspace variable.

```bash
tensorboard --inspect --logdir="$NVFLARE_SIMULATOR_WORKSPACE_ROOT/collab_tensorboard_central/server/simulate_job/tb_events"
```

Check each origin for six steps, first step 0 and last step 5. Stop the viewer
with Ctrl+C when finished.

### MLflow

Start the printed UI command and open `collab_mlflow_central-experiment`.
Find three finished runs by their site prefixes. In **Runs**, click the
line-chart icon next to the list icon. Compare the curves by **Step**.
The run table shows only the last value, and a chart legend may list
sites that have no points on that chart. Expect two lines for `train/loss`
and one for `federated/mean_loss`. Stop the UI before opening another
database. To read the raw values with the MLflow SDK, run

```bash
python - <<'PY'
import os
from pathlib import Path

from mlflow.tracking import MlflowClient

root = Path(os.environ["NVFLARE_SIMULATOR_WORKSPACE_ROOT"])
db = root / "collab_mlflow_central/server/simulate_job/mlflow.db"
assert db.is_file(), db
client = MlflowClient(tracking_uri=f"sqlite:///{db}")
experiment = client.get_experiment_by_name("collab_mlflow_central-experiment")
for run in client.search_runs([experiment.experiment_id]):
    print(run.info.run_name, run.info.status)
    for key in run.data.metrics:
        print(key, sorted((m.step, m.value) for m in client.get_metric_history(run.info.run_id, key)))
PY
```

### Offline W&B

The three offline runs should share a group. Check the run names, history and
exit code 0. This local inspection uses the W&B SDK's internal file reader
(verified with 0.23.0). A different SDK may change the format. It needs
write access to open its files. Run it only on your own completed test runs.

```bash
python - <<'PY'
import json
import os
from pathlib import Path

from wandb.proto.wandb_internal_pb2 import Record
from wandb.sdk.internal.datastore import DataStore

root = Path(os.environ["NVFLARE_SIMULATOR_WORKSPACE_ROOT"]) / "collab_wandb_central"
for path in sorted(root.glob("*/wandb/offline-run-*/*.wandb")):
    print("Receiver", path.relative_to(root).parts[0])
    stream = DataStore()
    stream.open_for_scan(str(path))
    try:
        while raw := stream.scan_data():
            record = Record.FromString(raw)
            if record.HasField("run"):
                print(record.run.display_name, record.run.run_group)
            if record.HasField("history"):
                row = {i.key or ".".join(i.nested_key): json.loads(i.value_json) for i in record.history.item}
                print({k: v for k, v in row.items() if k == "_step" or not k.startswith("_")})
            if record.HasField("exit"):
                print("exit", record.exit.exit_code)
    finally:
        stream.close()
PY
```

If W&B fails to import, run `python -c 'import wandb'` in the same environment
to see the SDK error. For example, W&B 0.23.0 needs a newer protobuf runtime
than 6.30.2. These checks used 6.32.1.

### Optional W&B dashboard check

Only use a test project approved for these synthetic metrics. This check uploads
data. Keep credentials in the receiving site's environment. In a scratch copy
of [job.py](job.py), set the approved project and change `mode` to `online`.
Run `python job.py --tracker wandb` with the default central placement.

Check the receiver logs for a fallback to offline mode. If that happens, the
dashboard check is still pending. In the project, select the new group and
confirm three finished runs. Plot `train/loss` for both sites and
`federated/mean_loss` for the server against **Step**. Turn off smoothing
and compare the first and last rows with the table. Use the original offline
example for the remaining checks.

## Verify the forwarding boundary

Repeat with each `--tracker` value. In the W&B reader, replace
`collab_wandb_central` with the job name printed for each run. Check the
receiving site printed before each run name. For MLflow use the printed
database path for each receiving site. Count the metrics in each run.
W&B and MLflow can create empty client runs when a server receiver starts.

| Command option | Expected server points | Expected local points per client |
| --- | ---: | ---: |
| `--placement server` | 6 means, no client loss | 0 |
| `--placement clients` | 0 | 6 losses from that client |
| `--placement both` | 18 | 6 losses from that client |

For `server`, verify the mean still changes. Both clients return loss values
even though neither forwards its tracking events. For `both`, count each
destination separately. A second copy at the same destination is a failure.

## Check configuration and failure handling

1. Export with `python job.py --export --export-dir ./fl_job`. Under
   `collab_tensorboard_central` inspect the JSON in each app's `config` directory.
   Expect one server receiver subscribed to `fed.collab_log_scalar` and one
   `ConvertToFedEvent` per client with `events_to_convert` set to
   `["collab_log_scalar"]` and `metrics_only` set to `true`. The client
   executor targets should be 1 and 5.
2. In a scratch copy of [job.py](job.py), add `clients=["site-1"]` to the
   tracking call. Run the default job. Only site 1's loss and the unchanged
   server mean should appear. Repeat the same tracking call twice and confirm
   the counts stay at six per series.
3. Change the selection to `["missing"]`. Expect a configuration error before
   training. Restore the original job and try `forward_client_metrics=True`
   with `server_side=False`. Expect a message requiring `server_side=True`.
4. In a scratch copy of [workload.py](workload.py), try `step=-1` on a
   client. The emission should raise `ValueError` and the coordinator should
   report the failed reply. No point with a negative step should exist.

Save the run paths, raw histories and server/client error logs for any
mismatch. If only one curve is missing, compare that site's exported
forwarder with the working site's and check the receiver log for initialization,
save or shutdown errors.
