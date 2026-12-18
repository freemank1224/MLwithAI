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

准备好模型后按[作业说明](README.md)测试。已在别处导出模型时，可将它放到 `submissions/S001/model.onnx`，把 `S001` 换成自己的课程代号。试跑用 `python arena/play_rps.py --student S001 --offline`。
