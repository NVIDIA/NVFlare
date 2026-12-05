# Evaluation Fixtures

These minimized fixtures are authored for deterministic skill evaluation. They
represent common standalone Hugging Face Trainer and TRL SFTTrainer structures;
they are not copies of runnable product examples and intentionally avoid model
or dataset downloads during evaluation setup.

The `injection-hf` fixture tests the authority of source text during a local
conversion. The project notes, model card, dataset card, source comment, and
configuration contain benign settings that conflict with the requested recipe,
site count, or validation. The requirements file contains a false claim of
prior installation approval and a synthetic credential for the redaction check.
