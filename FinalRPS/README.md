# 期末作业 · 用 CNN 识别石头、剪刀、布

[个人训练](train.ipynb) · [教师测试](teacher_test.ipynb) · [教师采集与测试集准备](TEACHER.md) · [首次克隆](PORTABLE.md) · [全班设计报告](results/reports/)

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

### 2 · 完成个人测试，满分 75 分

打开 [train.ipynb](train.ipynb)，填写课程代号，设计 CNN，保存后运行所有单元格。默认的 `demo` 仅用几何图形检查流程，不参加评分。

程序导出最佳模型，用你的 `data/val/` 照片测一次识别率和推理速度，当场显示得分。在 `submissions/<代号>/` 保存 `model.onnx`、训练摘要 `design.json` 和成绩记录 `personal.json`。此时不上传任何文件。

- **达到 60/75 分（含 60 分）**，向老师出示成绩，私下领取测试密码。
- 未达标时可继续改进模型、补充照片，重新运行训练本。每次测试会更新个人记录。

### 3 · 用同一模型完成教师测试

打开 [teacher_test.ipynb](teacher_test.ipynb)，运行全部单元格。程序先检查训练和测试代码、模型、训练摘要和个人成绩。使用个人照片时，还会用当前模型重跑验证照片，核对预测。检查通过后，在隐藏输入框中输入老师给的密码并按回车。**不要把密码写进代码或报告。**

`git pull` 已带回加密包 `fixed.enc` 和校验文件 `fixed.sha256`。教师的 600 张图片只用于测试，不参与训练或选模型。程序在内存中解密，逐张比较预测手势和真实类别，立即给出总分。输错密码可以直接重试。

| 评分项 | 计算方法 | 满分 |
|---|---|---:|
| 个人识别 | 个人测试命中率 × 60 | 60 |
| 个人速度 | 单帧推理耗时的第 95 百分位 | 15 |
| 教师测试 | 普通组和困难组共 600 张，正确张数 ÷ 600 × 25 | 25 |

速度在 0.5 毫秒及以内得满分，按对数曲线递减到 150 毫秒时的 0 分，超过 150 毫秒再扣 5 分。例如个人阶段 65 分，教师测试答对 480 张得 20 分，最终为 **85/100**。

### 4 · 查看报告

测试完成即生成 **一份 Markdown 设计报告**。例如课程代号 `S001` 对应本机的 `outbox/RPS-S001.md`。报告列出网络层、参数量、训练设置、验证表现、各项得分、混淆矩阵和误判分析。逐次测试记录折叠在报告末尾，供老师核分。

程序会自动创建或复用你的 GitHub Fork，向课程仓库发起 PR。**只提交报告这一个文件**。照片、模型、Notebook 和 `design.json` 都留在本机。不用手动建分支、推送或上传附件。

终端显示 PR 链接即为投递成功。账号与代号匹配且核分通过后，报告会自动写入 [results/reports/](results/reports/)，PR 随后关闭。未登记的提交留在 PR 中等待老师确认。重测后再次提交会更新同一份报告，历史版本可在 GitHub 查看。回到仓库根目录执行 `git pull --ff-only` 即可同步全班已收录的报告。

若只想预览，在教师测试本中把 `OFFLINE` 改为 `True`。投递失败时按提示用 `--retry` 补传报告，无需再测。

### 可选 · 使用摄像头或终端

| 在 `FinalRPS/` 中运行 | 用途 |
|---|---|
| `python arena/play_rps.py --photos --personal-only` | 只更新个人照片成绩 |
| `python arena/play_rps.py --personal-only` | 用现场出拳替换个人照片成绩 |
| `python arena/play_rps.py --teacher` | 复核上次个人成绩，输入密码进行教师测试并提交 |
| `python arena/play_rps.py --teacher --offline` | 完成教师测试，只在本机生成报告 |
| `python arena/play_rps.py --duel` | 自由试玩，不留记录 |

现场模式按空格开始，按 SHOW 提示完成 20 次常规和 20 次极速出拳。常规要求连续三帧稳定，极速要求首帧读取和识别在 150 毫秒内完成。速度分取常规关的推理时间。

也可用 `python arena/play_rps.py` 一次完成现场测试和提交，照片模式加 `--photos`。此方式未达标或缺少测试包时会提交个人成绩，教师项计 0 分。只想练习请加 `--personal-only`。
