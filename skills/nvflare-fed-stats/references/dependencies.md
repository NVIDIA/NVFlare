# FedStats Dependency Requirements

## NVFLARE setup

Check for `nvflare` on `PATH` in the host-selected environment with
`command -v nvflare`. If present, use it. If absent, run
`python -m nvflare.cli --version` with the host-selected Python interpreter.
If the probe succeeds, use that interpreter's `-m nvflare.cli` prefix for
each `nvflare` command shown in the workflow. Run module commands from a
trusted working directory outside the inspected data or project and pass
absolute input paths.

Use the [shared install workflow](../../nvflare-shared/references/dependency-install.md)
only if the launcher is absent and the interpreter reports the `nvflare`
package is missing. Include `nvflare` in the audited plan unless an applicable
requirements file supplies it. Include any other missing inputs already
established by the request and project requirements. Review additional
dependencies identified by the inspector before running the job.

When installation is needed, start inspection only after the approved install
succeeds and the CLI is available in that same environment. If installation
is blocked, report the blocker. If the launcher or installed module fails,
report the actual launch, dataset, or capability error.

## Job requirements

Use the detected data modality, the loader the generated client will use, and
the statistics requested by the user or selected from designated settings.
Use the project's applicable requirements and constraints first. For a required
package those files leave undeclared, use the corresponding bundled requirement.

| Job input or statistic | Bundled requirement |
| --- | --- |
| Tabular data, including an accepted companion-labels follow-up | [pandas](../assets/requirements/tabular/requirements.txt) |
| PNG, JPEG, BMP, or TIFF with the default Pillow loader on Python 3.11+ | [NumPy and Pillow](../assets/requirements/pillow/requirements.txt) |
| DICOM with a pydicom loader | [NumPy and pydicom](../assets/requirements/dicom/requirements.txt) |
| NIfTI with a nibabel loader | [NumPy and nibabel](../assets/requirements/nifti/requirements.txt) |
| Requested quantiles, including a median | [fastdigest](../assets/requirements/quantiles/requirements.txt) |

Use the applicable project requirements for a different loader reused from
authorized source. Installing the bundled Pillow dependencies requires
Python 3.11 or newer. On Python 3.10, report the interpreter requirement as
an install blocker. For quantiles, the package is optional for the rest of the
job and a source build requires a Rust toolchain.

Inventory the applicable package versions in the host environment. When an
install is needed, apply the [shared dependency install workflow](../../nvflare-shared/references/dependency-install.md).
Pass each selected requirements file as a separate `-r` input in one install
command with the applicable constraints. Audit and preview that plan, including
the selected files, package sources, and target interpreter, then obtain
approval under the shared rules. The bundled files declare direct dependencies.
When approval covers an exact package set, use the reviewed lockfile and package
source approved for the target environment.

When the run has no user reply channel and approval is unavailable, report the
missing dependencies and redacted install plan. Finish any work that can
proceed independently and preserve generated code as an unvalidated draft. A
delivery receipt leaves approval pending. Return the blocker after independent
work finishes.
