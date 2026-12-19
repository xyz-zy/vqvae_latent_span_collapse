"""Like train.py, but calls fit exactly once.

train.py runs `LightningCLI(...)` (which already executes the `fit` subcommand) and then calls
`trainer.fit` again. With `resume_from_checkpoint` set, that second call reloads the old resume
checkpoint after max_epochs is reached and trains again. Run with PYTHONPATH=<checkout>.
"""
from pytorch_lightning.cli import LightningCLI

if __name__ == "__main__":
    LightningCLI(save_config_overwrite=True)
