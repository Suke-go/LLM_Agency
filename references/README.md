# References

Local reference repositories may be cloned under `references/repos/`, which is
ignored by Git. They are used only to inspect implementation patterns.

Useful references:

- `steering-vectors/steering-vectors`: PyTorch hook-based steering vectors.
- `nrimsky/CAA`: original CAA-style contrastive activation addition code.

On Windows, the CAA repository can hit long-path checkout issues because it
contains result filenames with many encoded parameters. Prefer sparse checkout
or inspect it on Linux/WSL if needed.
