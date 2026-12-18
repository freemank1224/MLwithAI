# 期末作业 · 用 CNN 识别石头、剪刀、布

[训练 Notebook](train.ipynb) · [教师采集与测试集准备](TEACHER.md) · [首次克隆](PORTABLE.md) · [全班设计报告](results/reports/)

已克隆课程仓库的同学在仓库根目录运行下面三行。不用下载压缩包。

```bash
git pull --ff-only
cd FinalRPS
python -m pip install -r requirements.txt
```

首次交作业前安装 [GitHub CLI](https://cli.github.com/) 并运行一次 `gh auth login`，登录自己的 github.com 账号。仓库公开，报告、成绩和 GitHub 账号都能被看到，请用老师分配的课程代号，避免填写真实姓名或学号。只在本地练习时不需要登录。

**只改两格**，填写课程代号，设计 CNN 并调整训练超参数。标明「公共适配 · 请勿修改」的单元格负责数据处理、训练、验证和模型导出。以下命令都在 `FinalRPS/` 下运行。

### 1 · 准备自己的手势照片

使用课程的 Python 3.10、PyTorch 2.5.1 环境。已有照片可直接放到 `data/train/` 和 `data/val/`，每组分 `rock`、`paper`、`scissors` 三个子目录。也可分两次用摄像头采集。

```bash
python arena/capture.py --split train
python arena/capture.py --split val
```

1 石头、2 布、3 剪刀，空格单拍，B 连拍，Q 退出。建议训练每类 50 张，换场景另拍每类 15 张验证。避免把相邻的连拍照片拆到两组。

### 2 · 训练并导出

打开 [train.ipynb](train.ipynb)，填写课程代号和 CNN，运行全部单元格。最后一格自动保存 `submissions/<代号>/model.onnx` 和本机训练摘要 `design.json`。默认 `demo` 用几何图形检查流程，不能交作业。

### 3 · 测试并交作业

老师随仓库发布固定集后，拉取代码就会获得 `fixed.npz` 和 `fixed.sha256`。它们与 Notebook 同级，不要改动。测试和提交只需运行一条命令。

```bash
python arena/play_rps.py
```

按空格开始，按 SHOW 提示完成 20 次常规和 20 次极速出拳。常规要求连续三帧稳定，极速要求首帧读取和识别在 150 毫秒内完成。没有摄像头时用 `python arena/play_rps.py --photos`，个人部分改用 `data/val/`。两种方式都自动追加同一份固定测试，使用同一个模型。

| 项目 | 分数 |
|---|---:|
| 个人测试命中率 × 60 | 60 |
| 固定测试集正确率 × 25 | 25 |
| 单张推理速度 | 15 |

固定文件缺失或校验失败时仍能提交，**固定项计 0 分，最高 75 分**。速度按第 95 百分位推理耗时计算，0.5 毫秒及以内满分，150 毫秒时降到 0，超过再扣 5 分。摄像头模式的速度分使用常规关推理耗时。

### 4 · 查看报告

测试完成即生成 **一份 Markdown 设计报告**。例如课程代号 `S001` 对应本机的 `outbox/RPS-S001.md`。报告列出网络层、参数量、训练设置、验证表现、各项得分、混淆矩阵和误判分析。逐次测试记录折叠在报告末尾，供老师核分。

程序会自动创建或复用你的 GitHub Fork，向课程仓库发起 PR。**只提交报告这一个文件**。照片、模型、Notebook 和 `design.json` 都留在本机。不用手动建分支、推送或上传附件。

终端显示 PR 链接即为投递成功。账号与代号匹配且核分通过后，报告会自动写入 [results/reports/](results/reports/)，PR 随后关闭。未登记的提交留在 PR 中等待老师确认。重测后再次提交会更新同一份报告，历史版本可在 GitHub 查看。回到仓库根目录执行 `git pull --ff-only` 即可同步全班已收录的报告。

只想预览可加 `--offline`。上传失败时，重新测试前先按终端提示运行 `--retry` 补传。下一次完整测试会替换本机同一代号的报告。
