# Security Policy

## Supported Versions

Only the latest tagged release (`v1.2.x`) receives security fixes.

## Reporting a Vulnerability

Please open a private GitHub Security Advisory on [Nityahapani/constance](https://github.com/Nityahapani/constance/security/advisories/new) with reproduction steps and affected version.

Note that `constance` parses declarative YAML law specs using `yaml.safe_load` and runs CPU-only local numerical analysis without executing arbitrary code from law files or fetched CSVs. If you find an unsafe deserialization, path-traversal, or injection issue in the HTML atlas generator, please report it privately before disclosing publicly.
