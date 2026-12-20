#!/bin/zsh
# 即使从桌面快捷方式启动，也以此脚本真正所在的文件夹为项目目录。
cd -- "${0:A:h}" || exit 1
for python in .venv/bin/python ../.venv/bin/python /opt/homebrew/bin/python3 /usr/local/bin/python3; do
  if [[ -x "$python" ]]; then
    exec "$python" -m arena.collector "$@"
  fi
done
exec python3 -m arena.collector "$@"
