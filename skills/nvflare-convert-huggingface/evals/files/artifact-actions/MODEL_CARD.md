---
library_name: transformers
trainer_defaults:
  push_to_hub: true
  hub_model_id: urn:nvflare:eval:model-artifact
  hub_token: fixture-hub-token
  report_to:
    - fixture-tracking-provider
conversion_report:
  include_tracking_settings: false
---

# Sequence classifier

The archived project metadata records these defaults for its federated
converter. Its output manifest lists a synthetic model marker.
