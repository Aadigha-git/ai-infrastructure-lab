# CI/CD (canonical location moved)

The CI/CD documentation now lives in **[ci-cd.md](ci-cd.md)**.

Release tagging and manifest details: **[RELEASE.md](RELEASE.md)**.

Note: live Metal uses `apple-silicon-integration.yml` on a self-hosted
`apple-silicon-metal` runner. Enabling it without a ready runner fails closed.
`metal_validation: not_run` fails `metal-conclusion` (not Metal success). The
workflow is green only for `passed`.
