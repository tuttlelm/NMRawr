# Releasing NMRawr to PyPI

Releases are published by `.github/workflows/publish.yml` when a GitHub release is published.
It uses PyPI "trusted publishing", so no token is stored in the repository. The versions
published so far are development snapshots (`0.0.1.devN`), not releases.

## One-time setup (done 16 Dec 2026)

A PyPI name is only held once a first release has been uploaded; a "pending publisher" lets
the first publish from GitHub create the project.

1. On PyPI, **Account settings, Publishing**, a pending publisher with:
   - PyPI project name: `nmrawr`
   - Owner: `tuttlelm`
   - Repository name: `NMRawr`
   - Workflow name: `publish.yml`
   - Environment name: `pypi`
2. On GitHub, the repository's **Settings, Environments**: an environment named `pypi`.

## Making a release

1. Set `version` in `pyproject.toml` and commit it to `main`.
2. Build and check locally: `uv build`, then `uvx 'twine>=7' check --strict dist/*` (older
   twine rejects metadata version 2.5). Look through both the sdist and the wheel for anything
   that should not be public; the sdist holds the tracked files except `old_scripts/` and
   `CLAUDE.md`, which `pyproject.toml` leaves out.
3. On GitHub, **Releases, Draft a new release**: create a tag `v<version>` (for example
   `v0.0.1.dev1`) targeting `main`, then publish the release. For a development snapshot,
   tick "Set as a pre-release".
4. The workflow checks that the tag matches the version, builds the sdist and wheel, runs
   `twine check`, and publishes. The first successful publish creates the PyPI project and
   claims the name.

## Notes

- A version such as `0.0.1.dev1` is a pre-release. While no final release exists,
  `pip install nmrawr` (and uv) still installs the newest snapshot, as the only versions there
  are (checked with `0.0.1.dev0`, 16 Dec 2026); once a final release exists, snapshots need
  `--pre`.
- PyPI releases cannot be replaced: a version number can be used only once, and deleting a
  release does not free it. The next snapshot after `0.0.1.dev0` is `0.0.1.dev1`.
