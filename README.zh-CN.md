# release-flow-template

一条基于 **dev 集成分支 + release-please** 的自动化发版流水线。功能 PR 全部合入 `dev`，
机器人累积一个版本 PR；合并版本 PR 后自动打 tag、建 Release，并把 `dev` 的提升提交到 `main`。

本文件从**仓库管理员视角**说明：流程怎么走、模板建仓后必须补哪些配置、分支保护怎么配。

English version: [README.md](README.md).

---

## 1. 流程总览

```
 功能 PR ──squash──┐
 功能 PR ──squash──┼──▶  dev  ──▶  版本 PR (draft, base=dev)  ──┬──▶  tag vX.Y.Z + Release
 功能 PR ──squash──┘   ▲          chore(dev): release X.Y.Z    │
                       │                                        │
                       │                                        └──▶  提升 PR (dev → main)
                       └──────────── 开发者继续提交 ◀────────────────────┘
```

| 阶段 | 触发 | 谁来做 |
|---|---|---|
| 打标签 | 对 `dev` 提 PR | `pr-labels.yml` 自动打 `type: <type>` |
| 累积版本 PR | push 到 `dev` | `release-please.yml` 维护 draft 版本 PR |
| 发版 | 合并版本 PR | 同上 → release-please 打 tag + 建 Release |
| 落地 main | 版本 PR 合并后 | `promote.yml` 自动开 `dev → main` PR 并合并 |

### 关键设计约束

- **版本号只由 PR 标题推导。** 所有 PR 必须用 Conventional Commits 标题
  （`feat` / `fix` / `perf` / `docs` / `chore` / `build` / `ci` / `refactor` / `style` / `test` / `revert`）。
  因此 `dev` 必须**只允许 squash 合并**，让 PR 标题成为 commit 标题。
- **只有 feat / fix / perf / `!` / `BREAKING CHANGE` 会发版。**
  `docs`、`chore` 等只进 release notes，不单独触发版本 PR。
- **`dev → main` 必须用 merge commit。** squash 会让两条历史彻底分叉，
  下一轮提升时两边的 `version.txt` 无法对齐，合并直接冲突，流程卡死。
- **`main` 上不允许直接提交。** 任何绕过 `dev` 的提交都会让提升守卫拒绝自动合并
  （见 §4 的分叉保护）。

---

## 2. 模板建仓后必须完成的配置

用本模板创建仓库后，**下面每一项不做，流程都跑不通**。建议按顺序执行。

### 2.1 开启 Actions 写权限（必须）

仓库默认只给 `GITHUB_TOKEN` 读权限，release-please 会因此无法建 PR：

```sh
gh api -X PUT repos/<owner>/<repo>/actions/permissions/workflow --input - <<'EOF'
{"default_workflow_permissions":"write","can_approve_pull_request_reviews":true}
EOF
```

不做会报错：`GitHub Actions is not permitted to create or approve pull requests`。

### 2.2 创建 `dev` 分支（必须）

模板只带 `main`。首个版本 PR 基于 `dev`，缺这个分支整个流程不会启动：

```sh
git checkout -b dev main && git push -u origin dev
```

### 2.3 退出模板模式（必须，仅新建仓库时）

本模板仓库带着一个 `.template-mode` 标记文件，处于**模板模式**：

- `version.txt` 与 `.release-please-manifest.json` 长期固定在 `0.0.0`
- 不发版、不打 tag、不把 `dev` 提升到 `main`

这样用模板新建的仓库拿到的就是干净的 `0.0.0` 起点，不会因为模板仓库自身
发布过版本而报错：

```
release-please failed: Invalid previous_tag parameter
```

新建仓库后，删掉该文件并提交到 `dev` 即可启用发版：

```sh
git rm .template-mode
git commit -m "chore: leave template mode"
```

首个版本由 `release-please-config.json` 的 `initial-version` 决定（默认 `0.1.0`）。

> **为什么不能只把版本号改成 0.0.0 了事**：`version.txt` 和 manifest 记录的是
> 「这条分支上最后一个已发布版本」。如果仓库已经有过 tag，却把 manifest 改成
> `0.0.0`，release-please 会拿 `0.0.0` 去比对所有 tag，全部对不上，于是判定
> 「从未发布」并重新从 `initial-version` 推算，最终与已存在的 tag 冲突、打 tag 失败。
> 因此「固定 0.0.0」必须和「停止发版」同时成立，这正是模板模式的用途。

### 2.4 合并策略（必须）

| 设置 | 值 | 原因 |
|---|---|---|
| Allow squash merging | **开启** | `dev` 唯一允许的合并方式 |
| Allow merge commits | **开启** | `dev → main` 的提升需要 |
| Allow rebase merging | 建议关闭 | 避免破坏「PR 标题即提交标题」的假设 |
| Allow auto-merge | **关闭** | 见下方说明 |

```sh
gh api -X PATCH repos/<owner>/<repo> --input - <<'EOF'
{"allow_squash_merge":true,"allow_merge_commit":true,"allow_rebase_merge":false,"allow_auto_merge":false}
EOF
```

> **为什么必须关闭 auto-merge**：release-please 创建的版本 PR 是 **draft**，
> 「人工合并版本 PR」正是发版信号。一旦开启仓库级 auto-merge，draft 版本 PR 会被
> 自动转正并合并，发版时机脱离人工控制。`promote.yml` 自己会为提升 PR 调用
> `--auto --merge`，失败时自动回退为直接合并，不依赖仓库级开关。

### 2.5 可选：使用 App Token

默认使用 `GITHUB_TOKEN`。它创建的 PR **不会触发其他 workflow**（GitHub 递归保护），
因此版本 PR 上跑不了 CI。若 `main` 配了必须通过的状态检查，提升 PR 会永远等不到
CI，必须换成 PAT 或 GitHub App token：

```sh
gh secret set RELEASE_PLEASE_TOKEN --body "<token>"
```

工作流里已是 `secrets.RELEASE_PLEASE_TOKEN || secrets.GITHUB_TOKEN`，配了就自动生效。

### 2.6 可选：同步 package.json 版本

`package.json` 的 `version` 不在 release-please 的更新范围内。若项目有 `package.json`，
把它加进 `release-please-config.json` 的 `extra-files`，否则它会与 `version.txt` 逐渐不一致：

```json
"extra-files": [
  { "type": "json", "path": "package.json", "jsonpath": "$.version" }
]
```

---

## 3. 分支保护规则建议

两条分支的职责不同：`dev` 管质量，`main` 管稳定性。

### 3.1 `dev`：只允许 squash、必须走 PR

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

| 规则 | 作用 |
|---|---|
| `pull_request` + `allowed_merge_methods: ["squash"]` | 强制 PR 标题成为提交标题，版本号才能推导 |
| `deletion` | 禁止删除集成分支 |
| `non_fast_forward` | 禁止 force-push 覆盖历史 |
| `required_approving_review_count` | 单人仓库设 `0`；有协作者时建议 `1` |

**不要**在这里配 required status checks，除非项目确实有 CI 工作流——否则每个 PR
都会永久卡在等待检查上。

### 3.2 `main`：禁止直接提交，只接受提升 PR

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

| 规则 | 作用 |
|---|---|
| `allowed_merge_methods: ["merge"]` | **必须**，提升 PR 靠 merge commit 落地 |
| `deletion` / `non_fast_forward` | 保护发布分支 |
| 不限定 `required_reviewers` | 提升 PR 由机器人创建，需保证它能合并 |

> `main` 的 ruleset 用 `~DEFAULT_BRANCH` 而不是写死 `refs/heads/main`，
> 这样默认分支持久有效，不受改名影响。

### 3.3 两条分支都不应启用的规则

- **Require linear history**：与 `main` 的 merge commit 提升冲突，直接导致流程失败。
- **Require status checks（无 CI 时）**：等于永久锁死，PR 永远等不到检查。

---

## 4. 分叉保护：流程什么时候会主动停下来

`promote.yml` 在自动合并前会做一次**试合并**（`git merge-tree`，不落地、不改工作区）：

- 如果「`main` 并入 `dev`」的结果与 `dev` 当前树一致 → 说明 `main` 上没有 `dev`
  缺失的内容，可以安全提升。
- 否则**主动失败**并列出 `main` 独有的提交。典型场景：有人直接 hotfix 到 `main`。

遇到这种情况的处理方式：把 `main` 上的改动 cherry-pick 回 `dev`（或把 `main` 合并进
`dev`）后重跑，**不要**去掉守卫。

> 这里用试合并而不是 `is-ancestor` 或三点 diff：每次提升都会在 `main` 上新增一个
> merge commit，ancestry 判断第二轮就会误拦；squash 提升后三点 diff 也会误报。

---

## 5. 日常操作速查

```sh
# 1. 功能开发：从 dev 切分支，PR 标题用 Conventional Commits
git checkout dev && git pull && git checkout -b feat/my-change
# ... 提交 ...
gh pr create --base dev --title "feat(scope): description"

# 2. 合并 PR（必须 squash）
gh pr merge <pr> --squash

# 3. 发版：把版本 PR（draft）标记为 Ready for review，然后合并
#    合并后自动完成：打 tag → 建 Release → 提升 dev 到 main

# 4. 验证
gh release view v<version>
git log --oneline -5 main
```

### 常见现象

| 现象 | 原因 |
|---|---|
| 没有出现版本 PR | `dev` 上只有 docs/chore 等提交，属预期 |
| 什么都不发布、也不提升 | 仓库仍在模板模式，`.template-mode` 存在（见 §2.3） |
| 版本 PR 合并后没有 tag | 版本文件与已发布 tag 不一致，见 §2.3 的说明 |
| PR 拿不到 `type:` 标签 | PR 标题不符合 Conventional Commits |
| 提升 PR 没有自动合并 | `main` 禁止 merge commit，或存在无法通过的状态检查 |
| 提升失败并列出 main 独有提交 | 走 §4 的分叉保护 |

---

## 6. 已知限制

- **来自 fork 的 PR 无法自动打标签。** `pr-labels.yml` 使用 `pull_request` 事件，
  fork PR 只拿到只读 token。同仓库分支不受影响。若必须支持 fork，需改用
  `pull_request_target`，但请先确认该事件在目标仓库能正常启动——它曾在部分仓库上
  直接返回 `startup_failure`（0 job、无日志）。
- **版本号只能靠标题推导。** 错误的 PR 标题会产生错误的版本号；若已合并，可用
  `Release-As: X.Y.Z` footer 指定下一次版本。
