# 作业成绩

[records/](records/) 保存自动核对过的作业，每次提交一份 JSON。打开文件查看 `student_id`、`score.total` 和 `hidden` 统计。

要用表格查看全班成绩，在 `FinalRPS` 目录运行 `python -m arena.grades`。程序使用本机的原版测试文件核对记录，在这里生成 `grades.csv`。同一代号的多次提交各保留一行。
