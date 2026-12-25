# FedStats Dependency Requirements

## NVFLARE setup

Run `nvflare --version` in the host-selected environment before inspecting data.
On success, use that launcher for every NVFLARE command in the workflow.
If the shell cannot find the launcher on `PATH`, run
`python -m nvflare.cli --version` with the host-selected Python interpreter.
On success, use that interpreter's `-m nvflare.cli` prefix for every NVFLARE
command. Run module commands from a trusted working directory outside the
inspected data or project and pass absolute input paths.

Treat the SDK as missing only when the fallback reports that the top-level
`nvflare` package is absent, for example `No module named 'nvflare'`. Then use
the [shared install workflow](../../nvflare-shared/references/dependency-install.md)
and include `nvflare` in the audited plan unless an applicable requirements
file supplies it. For a known image job, use `nvflare~=2.10.0rc0` for a new SDK
installation. Include other missing inputs established by the request and
project requirements. Review additional dependencies identified by the inspector
before running the job.

When installation is needed, start inspection only after the approved install
succeeds and the CLI is available in that same environment. For a blocked
version probe or inspection, report the failing command, exit status, and
relevant redacted error. Failures from an installed launcher or module belong
to the launch, dataset, or capability check that produced them.

## Job requirements

Use the detected data modality, the loader the generated client will use, and
the statistics requested by the user or selected from designated settings.
Use the project's applicable requirements and constraints first. For a required
package those files leave undeclared, use the corresponding bundled requirement.

| Job input or statistic | Bundled requirement |
| --- | --- |
| Tabular data, including an accepted companion-labels follow-up | [pandas](../assets/requirements/tabular/requirements.txt) |
| PNG, JPEG, BMP, or TIFF with the default Pillow loader | [Image NumPy requirement](../assets/requirements/image/requirements.txt) and `Pillow==13.0.0` |
| DICOM with a pydicom loader | [Image NumPy requirement](../assets/requirements/image/requirements.txt) and `pydicom==3.0.2` |
| NIfTI with a nibabel loader | [Image NumPy requirement](../assets/requirements/image/requirements.txt) and `nibabel==5.4.2` |
| Requested quantiles, including a median | [fastdigest](../assets/requirements/quantiles/requirements.txt) |

Use the applicable project requirements for a different loader reused from
authorized source. Image jobs require Python 3.11 or newer and NVFLARE 2.10
or later for the shared histogram edges. For a host-provided SDK, check that
`nvflare.app_common.statistics.statistics_config_utils` exports both
`get_histogram_edges` and `validate_histogram_edges` during import preflight.
Report incompatible SDK or project constraints before running the job.

For quantiles, the package is optional for the rest of the
job and a source build requires a Rust toolchain. Do not install Rust or try
a source-build fallback automatically. Unless that build is explicitly
authorized through the shared install workflow, report the quantile blocker
and continue with the other selected statistics.

Inventory the applicable package versions in the host environment. When an
install is needed, apply the [shared dependency install workflow](../../nvflare-shared/references/dependency-install.md).
Pass each selected requirements file as a separate `-r` input in one install
command with the applicable loader pin and constraints. Audit and preview that
plan, including the selected files, package sources, and target interpreter, then obtain
approval under the shared rules. The bundled files declare direct dependencies.
When approval covers an exact package set, use the reviewed lockfile and package
source approved for the target environment.

When the run has no user reply channel and approval is unavailable, report the
missing dependencies and redacted install plan. Finish any work that can
proceed independently and preserve generated code as an unvalidated draft. A
delivery receipt leaves approval pending. Return the blocker after independent
work finishes.
