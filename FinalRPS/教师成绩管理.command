#!/bin/zsh
cd -- "${0:A:h}" || exit 1
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
umask 077
if [[ ! -s private/record.key || ! -s private/teacher-password.txt ]]; then
  print "请在保存有原始 private 目录的教师电脑上打开。"
  exit 1
fi
python=python3
for interpreter in .venv/bin/python ../.venv/bin/python; do
  if [[ -x "$interpreter" ]]; then
    python="$interpreter"
    break
  fi
done
if [[ ! -e private/roster.txt ]]; then
  printf '%s\n' '# 每行填写 GitHub用户名=课程代号。下行为示例，请在新行填入真实账号。' '# student-alice=S001' > private/roster.txt
fi
while true; do
  print
  print '猜拳 CNN · 教师成绩管理'
  print '1  编辑本机名单      2  按名单生成一次码      3  单独为一人发码'
  print '4  更新并查看成绩    5  打开发码目录          6  提前结束测试'
  print '0  退出'
  read -r 'choice?请选择  ' || exit 0
  case "$choice" in
    1) open -e private/roster.txt ;;
    2) "$python" -m arena.teacher issue --roster private/roster.txt && open private/codes ;;
    3)
      read -r 'student?课程代号  ' || exit 0
      read -r 'login?GitHub 用户名  ' || exit 0
      "$python" -m arena.teacher issue -- "$student" "$login" && open private/codes ;;
    4)
      "$python" -m arena.teacher export && open private/attempts.csv ;;
    5)
      if [[ -d private/codes ]]; then open private/codes; else print '尚未发码。'; fi ;;
    6)
      print '提前结束后会停止收取新成绩，并公开最高分报告。此操作不能撤销。'
      read -r 'who?输入课程代号或 * 代表全班，回车取消  ' || exit 0
      [[ -n "$who" ]] || continue
      read -r "confirm?目标为 $who 。输入 确认结课 继续  " || exit 0
      [[ "$confirm" == 确认结课 ]] || continue
      if [[ "$who" == "*" ]]; then
        "$python" -m arena.teacher close --all
      else
        "$python" -m arena.teacher close -- "$who"
      fi ;;
    0) exit 0 ;;
    *) print '请输入菜单编号。' ;;
  esac
done
