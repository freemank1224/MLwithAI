# 教师准备与收作业

## 一次性登记账号

在[仓库的 Actions 变量](https://github.com/freemank1224/MLwithAI/settings/variables/actions)中新建仓库变量 `RPS_STUDENTS`，每行一个「GitHub 用户名=课程代号」。以下为格式示例，实际填写班级名单，避免使用真实姓名或学号。

```text
student-alice=S001
student-bob=S002
```

学生只要登录自己的 GitHub 账号并运行测试。程序会自动创建或复用同名 Fork，向课程仓库提交一份 JSON。课程仓库的 GitHub Actions 只读取该文件，用主分支的程序重新核分。账号和代号匹配时，自动写入 `FinalRPS/results/records/` 并关闭 PR，不合并学生分支。未登记时保留 PR，补齐名单后可在 Actions 页面重新运行对应的收取任务。

## 准备固定测试集

在 `FinalRPS/hidden/` 放好获准用于课程的 JPG 或 PNG 图片。普通组和困难组各包含三类手势，组内每类数量相同，每类 1–100 张。原图不要和学生训练素材重复。

```text
hidden/
  normal/  rock/  paper/  scissors/
  hard/    rock/  paper/  scissors/
```

在 `FinalRPS/` 运行一次 `python -m arena.freeze`，生成 `fixed.npz` 和 `fixed.sha256`。当前仓库公开，数据包包含缩小的图像和标签。**仅当素材允许公开时**，用下面的命令发布这两个文件。原始图片不会随这两条路径提交。

```bash
git add -f -- fixed.npz fixed.sha256
git commit -m "发布本次作业固定测试集" -- fixed.npz fixed.sha256
git push origin main
```

学生再次 `git pull --ff-only` 即可同步。没有固定集时学生也能提交，固定项计 0/25。若测试集仅限班内分发，请保留在本地，含固定集成绩的 PR 需要教师用原件执行 `python -m arena.check_pr 42` 复核并手动收录，42 换为相应 PR 号。

## 查看成绩

拉取最新主分支，在 `FinalRPS/` 运行 `python -m arena.grades`，查看 `results/grades.csv`。学生控制本机，校验能发现换题、改分或统计不一致，不能证明预测确实来自指定模型。建议训练完成后再发布测试集。
