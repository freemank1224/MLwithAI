# 期末作业 · 用 CNN 识别石头、剪刀、布

[训练 Notebook](train.ipynb) · [教师准备测试集](TEACHER.md) · [首次克隆](PORTABLE.md) · [成绩目录](results/records/)

已克隆课程仓库的同学在仓库根目录运行下面三行。不用下载压缩包。

```bash
git pull --ff-only
cd FinalRPS
python -m pip install -r requirements.txt
```

首次交作业前安装 [GitHub CLI](https://cli.github.com/) 并运行一次 `gh auth login`，登录自己的 github.com 账号。用老师登记的课程代号，成绩和 GitHub 账号会公开显示。只在本地练习时不需要登录。

**只改两格**，填写课程代号，设计 CNN 并调整训练超参数。标明「公共适配 · 请勿修改」的单元格负责数据处理、训练、验证和模型导出。以下命令都在 `FinalRPS/` 下运行。

### 1 · 准备自己的手势照片

使用课程的 Python 3.10、PyTorch 2.5.1 环境。已有照片可直接放到 `data/train/` 和 `data/val/`，每组分 `rock`、`paper`、`scissors` 三个子目录。也可分两次用摄像头采集。

```bash
python arena/capture.py --split train
python arena/capture.py --split val
```

1 石头、2 布、3 剪刀，空格单拍，B 连拍，Q 退出。建议训练每类 50 张，换场景另拍每类 15 张验证。避免把相邻的连拍照片拆到两组。

### 2 · 训练并导出

打开 [train.ipynb](train.ipynb)，填写课程代号和 CNN，运行全部单元格。最后一格自动保存 `submissions/<代号>/model.onnx`。默认 `demo` 用几何图形检查流程，不能交作业。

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

程序使用登录账号自动创建或复用同名 Fork，并提交一条成绩 PR。你不用操作分支、手动创建 PR 或上传文件。**只发送课程代号、成绩、摘要和测试记录**，模型、图片和 Notebook 留在本地。

终端显示 PR 链接代表已投递。GitHub 自动核对账号、代号和分数，符合班级名单的记录进入 [results/records/](results/records/)，随后关闭 PR。未登记的记录保留在 PR 中等待老师确认。回到仓库根目录运行 `git pull --ff-only` 可查看已收录的成绩。

仅本机测试加 `--offline`。记录保存在 `outbox/`。上传失败时按终端打印的 `--retry` 命令补交。
