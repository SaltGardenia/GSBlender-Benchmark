# release-flow-template

An automated release pipeline built on a **dev integration branch + release-please**.
Feature PRs all merge into `dev`; the bot accumulates one release PR. Merging the
release PR tags the version, creates a GitHub Release, and promotes `dev` into `main`.

This document is written from the **repository administrator's point of view**: how the
flow works, what a repository created from this template must configure, and how to set
up branch protection.

中文版见 [README.zh-CN.md](README.zh-CN.md).

---

## 1. Flow overview

```
 feature PR ──squash──┐
 feature PR ──squash──┼──▶  dev  ──▶  release PR (draft, base=dev)  ──┬──▶  tag vX.Y.Z + Release
 feature PR ──squash──┘   ▲          chore(dev): release X.Y.Z       │
                          │                                          │
                          │                                          └──▶  promotion PR (dev → main)
                          └──────────── developers keep pushing ◀──────────┘
```

| Stage | Trigger | Handled by |
|---|---|---|
| Labeling | PR opened against `dev` | `pr-labels.yml` applies `type: <type>` |
| Accumulating a release PR | push to `dev` | `release-please.yml` maintains a draft release PR |
| Releasing | merging the release PR | Same workflow → release-please tags + creates GitHub Release |
| Landing on main | after the release PR merges | `promote.yml` opens a `dev → main` PR and merges it |

### Key design constraints

- **Versions are derived from PR titles only.** Every PR must use a Conventional Commits
  title (`feat` / `fix` / `perf` / `docs` / `chore` / `build` / `ci` / `refactor` /
  `style` / `test` / `revert`). This is why `dev` must **only allow squash merges**,
  so the PR title becomes the commit title.
- **Only feat / fix / perf / `!` / `BREAKING CHANGE` produce a release.** `docs`, `chore`
  and friends appear in release notes but never trigger a release PR on their own.
- **`dev → main` must use a merge commit.** Squashing would fork the two histories
  completely; on the next promotion `version.txt` cannot be reconciled and the merge
  conflicts, stalling the pipeline.
- **No direct commits to `main`.** Any commit that bypasses `dev` makes the promotion
  guard refuse to auto-merge (see §4, divergence protection).

---

## 2. Configuration a new repository must apply

Every item below is required — skip one and the pipeline will not work. Apply them in order.

### 2.1 Enable Actions write permission (required)

Repositories grant `GITHUB_TOKEN` read-only access by default, which prevents
release-please from opening PRs:

```sh
gh api -X PUT repos/<owner>/<repo>/actions/permissions/workflow --input - <<'EOF'
{"default_workflow_permissions":"write","can_approve_pull_request_reviews":true}
EOF
```

Otherwise you will see:
`GitHub Actions is not permitted to create or approve pull requests`.

### 2.2 Create the `dev` branch (required)

The template only ships `main`. The first release PR is based on `dev`; without that
branch the pipeline never starts:

```sh
git checkout -b dev main && git push -u origin dev
```

### 2.3 Leave template mode (required, new repositories only)

This template repository carries a `.template-mode` marker file and therefore sits in
**template mode**:

- `version.txt` and `.release-please-manifest.json` are pinned to `0.0.0`
- Nothing is released, tagged, or promoted to `main`

That is what lets a repository created from this template start from a clean `0.0.0`,
instead of failing because the template repository itself has published versions:

```
release-please failed: Invalid previous_tag parameter
```

In your new repository, delete the marker and commit it to `dev` to enable releases:

```sh
git rm .template-mode
git commit -m "chore: leave template mode"
```

The first version is determined by `initial-version` in `release-please-config.json`
(`0.1.0` by default).

> **Why changing the version number alone is not enough**: `version.txt` and the manifest
> record *the last version published on this branch*. If a repository already has tags but
> the manifest says `0.0.0`, release-please compares `0.0.0` against every tag, finds no
> match, concludes that nothing was ever released, recomputes from `initial-version`, and
> then collides with an existing tag — the tag push fails. Pinning `0.0.0` therefore
> requires stopping releases at the same time, which is exactly what template mode does.

### 2.4 Merge strategy (required)

| Setting | Value | Why |
|---|---|---|
| Allow squash merging | **on** | The only merge method `dev` accepts |
| Allow merge commits | **on** | Required for `dev → main` promotion |
| Allow rebase merging | off (recommended) | Keeps the "PR title is the commit title" assumption intact |
| Allow auto-merge | **off** | See the note below |

```sh
gh api -X PATCH repos/<owner>/<repo> --input - <<'EOF'
{"allow_squash_merge":true,"allow_merge_commit":true,"allow_rebase_merge":false,"allow_auto_merge":false}
EOF
```

> **Why auto-merge must stay off**: the release PR created by release-please is a
> **draft**, and merging it by hand *is* the release signal. With repository-level
> auto-merge enabled, the draft release PR is marked ready and merged automatically,
> taking release timing out of human control. `promote.yml` asks for `--auto --merge` on
> its own promotion PR and falls back to a direct merge if that is unavailable, so it
> does not depend on the repository-level switch.

### 2.5 Optional: use an App token

By default the workflows use `GITHUB_TOKEN`. PRs created with it **do not trigger other
workflows** (GitHub's recursion guard), so CI cannot run on the release PR. If `main`
requires status checks, the promotion PR will wait forever; switch to a PAT or a GitHub
App token:

```sh
gh secret set RELEASE_PLEASE_TOKEN --body "<token>"
```

The workflows already read `secrets.RELEASE_PLEASE_TOKEN || secrets.GITHUB_TOKEN`, so
setting it is enough.

### 2.6 Optional: keep package.json in sync

The `version` field in `package.json` is not updated by release-please. If your project
has one, add it to `extra-files` in `release-please-config.json`, otherwise it will drift
away from `version.txt`:

```json
"extra-files": [
  { "type": "json", "path": "package.json", "jsonpath": "$.version" }
]
```

---

## 3. Recommended branch protection

The two branches have different jobs: `dev` guards quality, `main` guards stability.

### 3.1 `dev`: squash only, must go through a PR

```sh
gh api -X POST repos/<owner>/<repo>/rulesets --input - <<'EOF'
{
  "name": "dev",
  "target": "branch",
  "enforcement": "active",
  "conditions": { "ref_name": { "include": ["refs/heads/dev"], "exclude": [] } },
  "rules": [
    { "type": "deletion" },
    { "type": "non_fast_forward" },
    {
      "type": "pull_request",
      "parameters": {
        "required_approving_review_count": 0,
        "allowed_merge_methods": ["squash"]
      }
    }
  ]
}
EOF
```

| Rule | Effect |
|---|---|
| `pull_request` + `allowed_merge_methods: ["squash"]` | Makes the PR title the commit title, so versions can be derived |
| `deletion` | Prevents deleting the integration branch |
| `non_fast_forward` | Blocks force-pushes that rewrite history |
| `required_approving_review_count` | `0` for a solo repository; `1` once you have collaborators |

**Do not** add required status checks here unless the project really has CI workflows —
otherwise every PR waits forever for checks that will never appear.

### 3.2 `main`: no direct commits, promotion PRs only

```sh
gh api -X POST repos/<owner>/<repo>/rulesets --input - <<'EOF'
{
  "name": "main",
  "target": "branch",
  "enforcement": "active",
  "conditions": { "ref_name": { "include": ["~DEFAULT_BRANCH"], "exclude": [] } },
  "rules": [
    { "type": "deletion" },
    { "type": "non_fast_forward" },
    {
      "type": "pull_request",
      "parameters": {
        "required_approving_review_count": 0,
        "allowed_merge_methods": ["merge"]
      }
    }
  ]
}
EOF
```

| Rule | Effect |
|---|---|
| `allowed_merge_methods: ["merge"]` | **Required** — the promotion PR lands via a merge commit |
| `deletion` / `non_fast_forward` | Protects the release branch |
| No `required_reviewers` | The promotion PR is opened by a bot; make sure it can merge |

> The `main` ruleset uses `~DEFAULT_BRANCH` instead of a hard-coded `refs/heads/main`,
> so it keeps working if the default branch is ever renamed.

### 3.3 Rules to avoid on both branches

- **Require linear history**: conflicts with the merge-commit promotion on `main` and
  breaks the pipeline outright.
- **Require status checks (when there is no CI)**: equivalent to a permanent lock — PRs
  never receive the checks they are waiting for.

---

## 4. Divergence protection: when the flow stops on purpose

Before merging automatically, `promote.yml` performs a **trial merge**
(`git merge-tree` — it does not touch the working tree):

- If merging `main` into `dev` yields the same tree as `dev` currently has, then `main`
  holds nothing that `dev` lacks and the promotion is safe.
- Otherwise the job **fails on purpose** and lists the commits that only `main` has. The
  typical case is a hotfix committed straight to `main`.

To recover, cherry-pick those changes back into `dev` (or merge `main` into `dev`) and
re-run. **Do not** remove the guard.

> This uses a trial merge rather than `is-ancestor` or a three-dot diff: every promotion
> adds a merge commit to `main`, so an ancestry check misjudges from the second cycle on,
> and a three-dot diff misfires after a squash promotion.

---

## 5. Day-to-day cheat sheet

```sh
# 1. Development: branch from dev, use a Conventional Commits title
git checkout dev && git pull && git checkout -b feat/my-change
# ... commit ...
gh pr create --base dev --title "feat(scope): description"

# 2. Merge the PR (squash only)
gh pr merge <pr> --squash

# 3. Release: mark the draft release PR "Ready for review", then merge it
#    Merging does the rest: tag → Release → promote dev to main

# 4. Verify
gh release view v<version>
git log --oneline -5 main
```

### Common symptoms

| Symptom | Cause |
|---|---|
| No release PR appears | `dev` only received docs/chore commits — expected |
| Nothing is released or promoted | The repository is still in template mode (`.template-mode` exists), see §2.3 |
| No tag after merging the release PR | Version files disagree with published tags, see the note in §2.3 |
| PR gets no `type:` label | The PR title is not a Conventional Commit |
| The promotion PR does not auto-merge | `main` forbids merge commits, or requires checks that cannot pass |
| Promotion fails and lists main-only commits | Divergence protection, see §4 |

---

## 6. Known limitations

- **PRs from forks cannot be labeled automatically.** `pr-labels.yml` uses the
  `pull_request` event, and fork PRs only receive a read-only token. Branches in the same
  repository are unaffected. Supporting forks would require `pull_request_target`, but
  verify first that the event starts in the target repository — it has returned
  `startup_failure` (zero jobs, no logs) on some repositories.
- **Versions come from titles alone.** A wrong PR title yields a wrong version; if it has
  already merged, use a `Release-As: X.Y.Z` footer to pin the next version.
