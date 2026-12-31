# Visualization backend for Holoscan Federated Analytics

This component functions as the visualization backend for Holoscan Federated Analytics applications. It offers the necessary REST APIs to deliver global statistics to the visualization frontend. The REST API service is built using Python and the [FastAPI](https://fastapi.tiangolo.com/) framework. Authorization and authentication are managed by the visualization frontend. At present, APIs are safeguarded with an encoded JWT, and a simple script is provided to generate the JWT needed for each REST API call.


## Configure and start the local demo

Run on the FLARE server host from the notebook directory. The backend reads results under `/tmp/output-server`. The setup script creates `app/.env` with a random signing key and a one-day test token lifetime. It keeps existing settings. Keep the key private and use only test data.

```bash
cd code/visualization/backend
python3 create_env.py
docker compose up --build
```

## Check the API

After running the [notebook](../../../holoscan_federated_analytics.ipynb), open another terminal in the backend directory. Generate a disposable token inside the running container. The frontend exposes this demo token to the browser.

```bash
TOKEN=$(docker compose exec -T web python create_test_token.py)
API=http://127.0.0.1:8000/api/v1
APP=endoscopy_out_of_body_detection
curl --fail -H "Authorization: Bearer $TOKEN" "$API/get_apps/"
curl --fail -H "Authorization: Bearer $TOKEN" "$API/get_stats_list/$APP/"
curl --fail -H "Authorization: Bearer $TOKEN" "$API/get_stats/$APP/"
```

For a specific result, append `?timestamp=YYYYMMDD_HHMMSS` to the last URL using a timestamp from the list. For a range use `$API/get_range_stats/$APP/$START/$END/` with two timestamps. Run `docker compose down` in the backend directory when finished.
