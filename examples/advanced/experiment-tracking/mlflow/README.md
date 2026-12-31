# MLflow Experiment Tracking with NVIDIA FLARE
 
## Example 1: Centralized MLflow Tracking

In this example:

- The client uses the MLflow writer to collect training metrics.
- Metrics are streamed to the server-side receiver.
- The server receiver then sends the metrics to an MLflow server (either remote or local).
- The same metrics can optionally be concurrently sent to TensorBoard for visualization.

**Use case**: When a consolidated, centralized view of all clients' training progress is required.

---

## Example 2: Lightning logger with MLflow Tracking

In this setup:

- The client uses the lightning specific flare.logger to collect training metrics.
- Metrics are streamed to the server-side receiver.
- The server receiver then sends the metrics to an MLflow server (either remote or local).
- The same metrics can optionally be concurrently sent to TensorBoard for visualization.
