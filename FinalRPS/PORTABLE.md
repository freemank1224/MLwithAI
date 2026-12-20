# 在新电脑上使用

第一次取得课程项目时，在已安装 Git 的电脑上运行以下命令。

```bash
git clone https://github.com/freemank1224/MLwithAI.git
cd MLwithAI
```

已克隆的同学在原仓库根目录运行 `git pull --ff-only` 即可。无需另下载压缩包。

训练用[课程环境](../README.md)，Python 3.10 和 PyTorch 2.5.1。若尚未安装课程依赖，先运行 `python -m pip install -r requirements.txt`。然后进入作业目录。

```bash
cd FinalRPS
python -m pip install -r requirements.txt
python -m jupyterlab train.ipynb
```

按[作业说明](README.md)先完成个人阶段，再运行 [教师测试](teacher_test.ipynb)。加密测试包随仓库拉取。首次正式提交前安装 GitHub CLI 并执行 `gh auth login`。

**已经在另一台电脑达标时**，复制原来的 `submissions/<代号>/` 完整目录（含 `model.onnx`、`design.json`、`personal.json`）和自己的 `data/val/`。照片模式会重放个人验证集。请保留自己的 CNN 代码及同版本的公共单元格。假设代号是 S001，可直接运行下面的命令，检查通过后输入本人的一次码。

```bash
python arena/play_rps.py --student S001 --teacher
```

正式测试会自动投递。换电脑仍使用同一个 GitHub 账号，次数和最高分保持不变。只想查询时将 `--teacher` 换成 `--status`。只带 ONNX 模型可用 `--student S001 --duel` 试玩。缺少匹配的训练记录和个人成绩时，请重新运行训练本。
