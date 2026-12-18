# 教师准备与收作业

## 一次性登记账号

在[仓库的 Actions 变量](https://github.com/freemank1224/MLwithAI/settings/variables/actions)中新建仓库变量 `RPS_STUDENTS`，每行一个「GitHub 用户名=课程代号」。以下为格式示例，实际填写班级名单，避免使用真实姓名或学号。

```text
student-alice=S001
student-bob=S002
```

学生运行测试后，程序自动发起 PR，只新增或更新 `FinalRPS/results/reports/RPS-<大写代号>.md` 这一份设计报告。所有人的报告都在[同一个目录](results/reports/)。程序不推送学生的代码、照片、模型或单独的记录文件。

- 账号和代号一一匹配时，GitHub Actions 使用主分支代码重新核分，核对报告正文，写入该文件并关闭 PR。不会合并学生分支。
- 未登记或绑定冲突时，报告留在 PR 中。补齐名单后，可在 Actions 页面重新运行对应的收取任务。也可用 `python -m arena.check_pr 42` 检查指定 PR，再核对本人身份。
- 同一代号仅保留**最近一次收录**的报告，大小写视为同一代号。旧版本在 Git 历史中。更新时还会检查上次收录的账号和版本，防止较早的 PR 覆盖新报告。教师手动写入的报告再次更新时需要人工确认。

## 准备固定测试集

在 `FinalRPS/hidden/` 放好获准用于课程的静态 **WebP、JPG、JPEG 或 PNG** 图片。格式可以混用，扩展名不区分大小写。普通组和困难组各包含三类手势，组内每类数量相同，每类 1–100 张。原图不要和学生训练素材重复。

```text
hidden/
  normal/  rock/  paper/  scissors/
  hard/    rock/  paper/  scissors/
```

要缩小学生拉取的文件，在 `FinalRPS/` 下运行一次以下命令。无需提前转图。

```bash
python -m arena.freeze --webp
```

程序居中裁剪原图，缩放到 64×64，再用 WebP 以质量 90 有损压缩，生成 `fixed.npz` 和 `fixed.sha256` 并显示大小。学生拉取新版代码后，照常测试即可。全班应使用同一份发布包。

如果希望保留缩放后的原始像素，改用 `python -m arena.freeze`，同样能读 WebP 原图。两种方式选一种。已有测试包时，先把旧的两个文件一起备份到仓库外，再生成新包。

当前仓库公开，数据包包含缩小的图像和标签。**仅当素材允许公开时**，用下面的命令发布这两个文件。原始图片不会随这两条路径提交。

```bash
git add -f -- fixed.npz fixed.sha256
git commit -m "发布本次作业固定测试集" -- fixed.npz fixed.sha256
git push origin main
```

学生再次 `git pull --ff-only` 即可同步。没有固定集时学生也能提交，固定项计 0/25。若测试集仅限班内分发，请保留在本地，含固定集成绩的 PR 需要教师用原件执行 `python -m arena.check_pr 42` 复核并手动收录，42 换为相应 PR 号。

## 查看成绩

在 [results/reports/](results/reports/) 点开任一文件即可查看设计、成绩与误判分析。要看全班表格，拉取最新主分支，在 `FinalRPS/` 运行 `python -m arena.grades`。本机的 `results/grades.csv` 每人一行。核对带固定分的报告需要同一版固定测试文件。

学生控制本机。自动检查能识别正文与记录不符、分数计算错误、固定集版本或统计不符，无法证明本机记录确实来自所述模型。公开的测试文件可以被查看，建议在训练完成后再发布，必要时抽查现场复测。
