# Split Sweeps into seed Shards with Drive checkpoints and git JSON sync

We partition the multi-seed **Sweep** into deterministic seed **Shards** across our two Colab Pro+ accounts (`--seeds 0,1,2` and `--seeds 3,4`), write per-**Run** outputs atomically to Google Drive with skip-on-resume, keep heavy `.pt` checkpoints on Drive, and pull lightweight per-**Run** JSON metrics locally to merge through git.

## Considered Options

- **Committing `.pt` checkpoints to git or Git LFS.** Rejected because 100 checkpoints bloat the repository, slow cloning in Colab, and risk hitting LFS storage quotas.
- **Running every seed on one Colab account without resume.** Rejected because it doubles wall-clock time on one account and loses progress whenever a Colab runtime disconnects.

## Consequences

- Two teammates never overwrite each other's files because every output is keyed by deterministic `run_id` (`dataset__arm__n<sample_size>__s<seed>`).
- Interrupted **Colab Jobs** resume cleanly at the next unfinished **Run** without repeating completed work.
- Zero-retraining **Probes** read `.pt` checkpoints directly from Google Drive, while the local statistical analyzer and figure generator only need the git-merged JSON metrics.
