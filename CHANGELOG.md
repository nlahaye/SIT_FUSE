# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.0.0] - 2026-12-12

- **Breaking (layout), compatible (behaviour)**: use-case code moved to sibling repositories (sitfuse-habs, sitfuse-firesmoke, eo-data-pull, sitfuse-fiftyone, sitfuse-microscopy, sitfuse-docs, naturenet-marine-studies); unused/legacy code moved to sitfuse-archive. Old module paths forward to the new packages and old config paths are symlinks, so existing commands and launcher plans run unchanged. See MIGRATION.md.
- Job launcher moved to the local-launcher package; `python -m sit_fuse.local_launcher` still works.
- compute_resources: CPU presets / thread resolution imported from local_launcher.cpus (was a copy).
- Path lookups for YAML-relative paths resolve the directory a config was given in (no change for regular files; symlinked configs keep resolving relative paths next to the link).
- pyproject: static version 2.0.0; myosuite/gymnasium moved to the `rtdbn-biomech` extra (pixi default environment still installs it).
