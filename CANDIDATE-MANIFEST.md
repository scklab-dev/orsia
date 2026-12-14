# Source manifest

## Public revision

Orsia Next replaces the [nine-library workspace](https://github.com/scklab-dev/orsia/tree/2e343b8c30d8cb8ecdadfa05f4d7703af0a86e5b) on the same public branch. The [upgrade notes](README.md#upgrading-from-the-nine-library-workspace) describe the main import changes. Use the Git revision to identify the source because several package versions are unchanged.

## Contents

- The [workspace manifest](pyproject.toml) lists the twelve libraries. The source includes their Python modules, native sources, headers, package metadata, tests and guides.
- The workspace includes the interpreter pin, Devbox and UV lockfiles, recipes, validation scripts, integration tests and diagrams. See the [development guide](DEVELOPMENT.md) for installation and checks.
- The [three notebooks](notebooks/README.md) include their saved outputs, support modules and the five-band scenario. The input preparation recipes remain available in the previous public revision.

This selection excludes development history, local contributor tools, a transfer benchmark that requires unpublished kernels, credentials, provider files, environments, caches and build products.

## License and scope

The root and all twelve libraries include the [Apache License, Version 2.0](LICENSE) and declare `Apache-2.0` in their project metadata. The [notebook guide](notebooks/README.md#provenance-and-attribution) identifies the external inputs and their attributions. Software checks and notebook runs do not establish instrument performance or retrieval accuracy.
