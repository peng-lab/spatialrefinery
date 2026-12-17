# Releasing

A step-by-step checklist for publishing `spatialrefinery` to [PyPI][]. It was written for the first pre-release,
`0.0.1rc1`; for later releases replace the version everywhere and skip the one-time phases (0 and 1).

How publishing works:

- `.github/workflows/release.yaml` builds the sdist and wheel once, then uploads them with
  [trusted publishing][] (OIDC), so there are no API tokens to create, store or rotate.
- **Running the workflow by hand** ("Run workflow" in the Actions tab) uploads to [TestPyPI][] as a dry run.
- **Publishing a GitHub release** uploads to the real PyPI.
- The version comes only from `version` in `pyproject.toml`. `spatialrefinery.__version__` and the docs read it from
  the installed package metadata.

```{warning}
PyPI and TestPyPI never accept the same filename twice, even after you delete a release. If an upload is broken, bump
the version (`0.0.1rc1` → `0.0.1rc2`) and try again.
```

## Phase 0: One-time accounts (about 15 min)

- [ ] Create a PyPI account at <https://pypi.org/account/register/> and verify your email address.
- [ ] Turn on two-factor authentication (PyPI requires it for publishing): *Account settings → Two factor
      authentication*, using a TOTP app or a security key. Save the recovery codes somewhere safe.
- [ ] Create a **separate** TestPyPI account at <https://test.pypi.org/account/register/>, verify its email address,
      and turn on 2FA there too.
- [ ] Check that you have **admin** rights on `peng-lab/spatialrefinery` on GitHub. You need them to create
      deployment environments.

## Phase 1: Register trusted publishers (one time, about 10 min)

The project doesn't exist on PyPI yet, so you register a *pending* publisher. It turns into a normal project on the
first successful upload.

- [ ] On PyPI, open *Your account → Publishing* (<https://pypi.org/manage/account/publishing/>). Under
      *Add a new pending publisher → GitHub*, fill in exactly:

  | Field             | Value             |
  | ----------------- | ----------------- |
  | PyPI Project Name | `spatialrefinery` |
  | Owner             | `peng-lab`        |
  | Repository name   | `spatialrefinery` |
  | Workflow name     | `release.yaml`    |
  | Environment name  | `pypi`            |

- [ ] Do the same on TestPyPI (<https://test.pypi.org/manage/account/publishing/>) with **Environment name
      `testpypi`**. All the other values stay the same.
- [ ] On GitHub, go to *Settings → Environments → New environment*, name it `pypi`, and click *Configure environment*.
      Recommended:
  - [ ] *Required reviewers*: add yourself, so every PyPI upload waits for one click of approval.
  - [ ] *Deployment branches and tags*: choose *Selected branches and tags* and add the tag rule `v*`.
- [ ] Create a second environment named `testpypi`. It doesn't need any protection rules.

## Phase 2: Release-prep pull request

- [ ] Start from an up-to-date `main`: `git switch main && git pull`.
- [ ] Create a branch: `git switch -c release/0.0.1rc1`.
- [ ] In `pyproject.toml`, set `version = "0.0.1rc1"`. Use the canonical [PEP 440][] form: not `0.0.1-rc1` or
      `0.0.1.rc1`.
- [ ] In `CHANGELOG.md`, rename the current `## [Unreleased]` section to `## [0.0.1rc1] - YYYY-MM-DD`, add a fresh
      empty `## [Unreleased]` above it, and add the link reference at the bottom of the file.
- [ ] Refresh the lockfile: `uv lock`. The project's own version is recorded in `uv.lock`.
- [ ] Run the local checks:
  - [ ] Tests: `hatch test` (or `uv run --group test pytest -n auto`).
  - [ ] Docs: `hatch run docs:build`. It runs with `-W`, so warnings fail the build.
  - [ ] Lint and format: `hatch check fmt` and `hatch check code` (or `prek run -a`).
- [ ] Build and inspect the distributions:
  - [ ] `rm -rf dist && uv build` produces `dist/spatialrefinery-0.0.1rc1.tar.gz` and
        `dist/spatialrefinery-0.0.1rc1-py3-none-any.whl`.
  - [ ] `uvx twine check --strict dist/*` passes. This is what PyPI uses to render the README.
  - [ ] `unzip -l dist/*.whl` lists only `spatialrefinery/**` (including `py.typed`) and
        `spatialrefinery-0.0.1rc1.dist-info/**` (including `licenses/LICENSE`).
  - [ ] `tar tzf dist/*.tar.gz` contains no secrets, data files, `experimental/` or `graphify-out/`.
  - [ ] In the output of `unzip -p dist/*.whl '*/METADATA' | head -60`, check `Version: 0.0.1rc1`,
        `License-Expression: BSD-3-Clause`, the `Requires-Dist` lines, and `Provides-Extra: czi` / `segmentation`.
- [ ] Smoke-test the wheel in a throwaway environment:

  ```bash
  uv venv /tmp/sr-wheel
  uv pip install -p /tmp/sr-wheel dist/*.whl
  /tmp/sr-wheel/bin/python -c "import spatialrefinery as s; print(s.__version__)"   # -> 0.0.1rc1
  ```

- [ ] Commit, push, and open a pull request. Wait for *Test*, *Check Build* and the Read the Docs preview to go
      green, then merge into `main`.

## Phase 3: TestPyPI dry run

- [ ] On GitHub, go to *Actions → Release → Run workflow*, keep the branch on `main`, and click *Run workflow*. From a
      terminal with the GitHub CLI, run `gh workflow run release.yaml --ref main`.
- [ ] Both jobs finish green: *Build distributions* and *Upload to TestPyPI*.
- [ ] Open <https://test.pypi.org/project/spatialrefinery/0.0.1rc1/> and check that the README renders and that the
      license, project links, classifiers and the "pre-release" marker look right.
- [ ] Install it into a clean environment. TestPyPI doesn't host the dependencies, so they have to come from real
      PyPI:

  ```bash
  uv venv /tmp/sr-test
  uv pip install -p /tmp/sr-test --prerelease=allow \
    --index-url https://test.pypi.org/simple/ \
    --extra-index-url https://pypi.org/simple/ \
    --index-strategy unsafe-best-match \
    "spatialrefinery==0.0.1rc1"
  /tmp/sr-test/bin/python -c "import spatialrefinery; print(spatialrefinery.__version__)"
  /tmp/sr-test/bin/python -c "from spatialrefinery import convert_to_ometiff, xenium_to_spatialdata"
  ```

- [ ] Optional: also install the extras (`"spatialrefinery[czi,segmentation]==0.0.1rc1"`) and run one small real
      conversion.
- [ ] If something is wrong, fix it in a new PR, bump to `0.0.1rc2`, and repeat this phase.

## Phase 4: Publish to PyPI

- [ ] On GitHub, go to *Releases → Draft a new release*.
  - [ ] *Choose a tag*: type `v0.0.1rc1` and select *Create new tag on publish*, with target `main`.
  - [ ] *Release title*: `v0.0.1rc1`.
  - [ ] *Description*: paste the `## [0.0.1rc1]` section of `CHANGELOG.md`, or click *Generate release notes*.
  - [ ] Tick **Set as a pre-release**.
- [ ] Click *Publish release*. This starts the *Release* workflow, which runs *Build distributions* and then
      *Upload release to PyPI*.
- [ ] If you added a required reviewer to the `pypi` environment, open the workflow run, click *Review deployments*,
      and approve.
- [ ] The run finishes green, and <https://pypi.org/project/spatialrefinery/0.0.1rc1/> is live.

## Phase 5: Verify and follow up

- [ ] In a clean environment, `pip install --pre spatialrefinery` (or `pip install spatialrefinery==0.0.1rc1`)
      installs `0.0.1rc1`. While no final release exists, a plain `pip install spatialrefinery` does not pick up a
      pre-release.
- [ ] Repeat the import checks from Phase 3.
- [ ] Optional: in Read the Docs, under *Versions*, activate `v0.0.1rc1` so the docs for that exact release stay
      available.
- [ ] Optional: add a PyPI badge to `README.md`: `https://img.shields.io/pypi/v/spatialrefinery`.
- [ ] Keep collecting changes under `## [Unreleased]`. For the final `0.0.1`, repeat Phases 2–5 with
      `version = "0.0.1"` and leave *Set as a pre-release* unticked.

## Troubleshooting

`invalid-publisher` from the publish step
: The values registered in Phase 1 don't exactly match the run. Check the owner, repository, workflow file name
  (`release.yaml`) and environment name (`pypi` or `testpypi`).

`File already exists`
: That version was already uploaded to this index. Bump the version. Deleting the release doesn't free the filename.

The workflow waits forever at *Upload release to PyPI*
: The `pypi` environment has a required reviewer. Approve the deployment from the workflow run page.

The tag and the uploaded version differ
: The tag name is only a label. The uploaded version is whatever `pyproject.toml` says at the tagged commit.

[pypi]: https://pypi.org/project/spatialrefinery/
[testpypi]: https://test.pypi.org/project/spatialrefinery/
[trusted publishing]: https://docs.pypi.org/trusted-publishers/
[pep 440]: https://peps.python.org/pep-0440/
