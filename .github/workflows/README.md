# Workflows

`actions.lock` is GitHub's [workflow dependency lockfile](https://docs.github.com/en/actions/concepts/security/workflow-dependency-lockfiles): it records the commit each action in `ci.yml` resolves to, and a job fails at setup when a `uses:` line is missing from it.

After changing or adding a `uses:` line, regenerate it with the `actions-lock` extension of the GitHub CLI (`gh extension install github/gh-actions-lock`, then `gh actions-lock` at the repository root) and commit the result with the workflow change. GitHub's [how-to](https://docs.github.com/en/actions/how-tos/secure-your-work/lock-workflow-dependencies) has the details.
