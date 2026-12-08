# FedStats Dependency Requirements

Use the detected data modality, the loader the generated client will use, and
the statistics requested by the user or selected from designated settings.
Use the project's applicable requirements and constraints first. For a required
package those files leave undeclared, use the corresponding bundled requirement.

| Job input or statistic | Bundled requirement |
| --- | --- |
| Tabular data, including an accepted companion-labels follow-up | [pandas](../assets/requirements/tabular/requirements.txt) |
| PNG, JPEG, BMP, or TIFF with the default Pillow loader | [NumPy and Pillow](../assets/requirements/pillow/requirements.txt) |
| DICOM with a pydicom loader | [NumPy and pydicom](../assets/requirements/dicom/requirements.txt) |
| NIfTI with a nibabel loader | [NumPy and nibabel](../assets/requirements/nifti/requirements.txt) |
| Requested quantiles, including a median | [fastdigest](../assets/requirements/quantiles/requirements.txt) |

Use the applicable project requirements for a different loader reused from
authorized source. For quantiles, the package is optional for the rest of the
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
