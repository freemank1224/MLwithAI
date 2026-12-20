"""学生端。只将加密的标准报告交给课程账号，正式次数以服务端回执为准。"""
import getpass
from hashlib import sha256
from time import sleep

from . import attempts, fixed, ledger, registry, upload
from .protocol import ROOT, make_report, verify_personal


def _credentials(student):
    login = upload._api("user")["login"].lower()
    try:
        code = getpass.getpass("输入老师发给你的个人一次码（隐藏输入） ").strip()
    except (EOFError, KeyboardInterrupt):
        raise ValueError("已取消。") from None
    proof = attempts._code_hash(code)
    return login, code, proof, _lookup(student, login, proof)


def _lookup(student, login, proof):
    try:
        raw, _ = registry.read(student)
    except upload._NotFound:
        raise ValueError("未登记此代号，请向老师领取一次码。") from None
    return ledger.view(raw, student, login, proof)


def _show(result):
    best = "暂无" if result["best"] is None else f'{result["best"]:.2f}/100'
    state = "已结课" if result["closed"] else "可继续"
    print(f'正式测试已收录 {result["count"]}/{attempts.MAX_ATTEMPTS} 次，最高分 {best}，{state}。')


def status(student):
    _show(_credentials(student)[-1])
    return 0


def _pending(student, proof):
    return ROOT / "outbox" / student.upper() / (ledger._tag(proof) + ".packet")


def _deliver(student, login, proof, path, initial):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > upload.MAX_PACKET:
        raise ValueError("没有找到待补传的加密记录，请确认使用了对应的一次码。")
    data = path.read_bytes()
    upload.check_packet(data)
    if data.split(b".")[1] != ledger._tag(proof).encode("ascii"):
        raise ValueError("投递记录与一次码不匹配。")
    request_id = sha256(data).hexdigest()
    current = initial
    if not current["used"] and not current["closed"]:
        try:
            upload.upload_packet(student, data, login)
            for delay in (0, 3, 5, 8, 12, 15):
                if delay:
                    sleep(delay)
                current = _lookup(student, login, proof)
                if current["used"] or current["closed"]:
                    break
        except (OSError, RuntimeError, ValueError, KeyError):
            print("暂未取得收录回执。")
    if current["used"] == request_id:
        path.unlink(missing_ok=True)
        _show(current)
        return 0
    if current["used"] or current["closed"]:
        _show(current)
        raise ValueError("正式测试已结束或一次码已用于另一份提交。")
    print("已保留本次加密记录。请稍后使用同一个码重新运行，本次会自动补传，不会重复计次。")
    return 2


def resend(student):
    login, _, proof, current = _credentials(student)
    return _deliver(student, login, proof, _pending(student, proof), current)


def run(predictor, personal):
    from .play_rps import _save
    verify_personal(personal, predictor.sha256)
    student = personal["student_id"]
    login, code, proof, current = _credentials(student)
    path = _pending(student, proof)
    if path.is_file():
        return _deliver(student, login, proof, path, current)
    if current["used"] or current["closed"]:
        _show(current)
        print("该码仅可查询，未进行新测试。")
        return 0
    password = ledger.test_password(current, code)
    if not (ROOT / "fixed.enc").is_file():
        raise ValueError("请先同步加密测试包。")
    hidden = fixed.evaluate_fixed(predictor, personal, password=password)
    if hidden["status"] != "ok":
        raise ValueError("教师测试文件缺失或无效，未扣次数。")
    report = make_report(student, predictor.sha256, personal["rows"], hidden,
                         mode=personal["mode"], design=personal["design"])
    _save(path, ledger.packet(report, proof))
    return _deliver(student, login, proof, path, current)
