"""用 Playwright Chromium 和画布视频流验收摄像头选择，不访问真实摄像头。"""
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


CAMERAS = """
(() => {
  const media = navigator.mediaDevices
  const devices = {mac:'MacBook Pro 相机'}
  const tracks = []
  media.enumerateDevices = async () => tracks.length
    ? Object.entries(devices).map(([deviceId,label])=>({kind:'videoinput',deviceId,label}))
    : [{kind:'videoinput',deviceId:'',label:''}]
  media.getUserMedia = async ({video,audio}) => {
    if (audio !== false) throw Error('不应请求录音')
    const id = video.deviceId?.exact || 'mac'
    if (!devices[id]) throw new DOMException('设备已离线','NotFoundError')
    const canvas = document.createElement('canvas')
    const ctx = canvas.getContext('2d')
    const stream = canvas.captureStream(15)
    const track = stream.getVideoTracks()[0]
    Object.defineProperty(track, 'label', {value:devices[id]})
    const settings = track.getSettings.bind(track)
    track.getSettings = () => ({...settings(),deviceId:id})
    tracks.push(track)
    const timer = setInterval(() => {
      if (track.readyState === 'ended') return clearInterval(timer)
      ctx.fillStyle = id === 'mac' ? 'blue' : 'green'
      ctx.fillRect(0,0,canvas.width,canvas.height)
    }, 60)
    return stream
  }
  window.testCameras = {
    devices, tracks,
    changed: () => media.dispatchEvent(new Event('devicechange')),
    unplug() {
      const track = tracks.at(-1)
      delete devices[track.getSettings().deviceId]
      track.stop()
      track.dispatchEvent(new Event('ended'))
      this.changed()
    }
  }
})()
"""


def run(page):
    errors = []
    page.set_default_timeout(6000)
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.add_init_script(CAMERAS)
    page.goto((Path(__file__).resolve().parents[1] / "collect.html").as_uri())
    select = page.locator("#cameraSelect")
    refresh = page.locator("#refreshCameras")
    viewer = page.locator("#viewer")
    assert page.evaluate("testCameras.tracks.length") == 0
    page.click("#openCamera")
    expect(viewer).to_have_attribute("data-mode", "live")
    expect(select.locator('[value="mac"]')).to_contain_text("MacBook Pro")

    # 先模拟系统主动通知，再模拟浏览器没有发出通知，需要手动刷新。
    page.evaluate("testCameras.devices.phone = 'iPhone 14 相机'; testCameras.changed()")
    expect(select.locator('[value="phone"]')).to_contain_text("iPhone 14")
    page.evaluate("testCameras.devices.second = '另一台 iPhone'")
    refresh.click()
    expect(select.locator('[value="second"]')).to_contain_text("另一台 iPhone")
    assert page.evaluate("testCameras.tracks.length") == 1

    # 选中列表里已离线的设备时，原镜头应继续预览。
    page.evaluate("delete testCameras.devices.second")
    select.select_option("second")
    expect(select).to_have_value("mac")
    expect(viewer).to_have_attribute("data-mode", "live")
    assert page.evaluate("testCameras.tracks[0].readyState") == "live"

    select.select_option("phone")
    expect(viewer).to_have_attribute("data-mode", "live")
    expect(select).to_have_value("phone")
    assert page.locator("#screen").evaluate(
        "v => v.srcObject.getVideoTracks()[0].getSettings().deviceId") == "phone"
    assert page.evaluate("testCameras.tracks[0].readyState") == "ended"
    page.click("#closeCamera")
    expect(viewer).to_have_attribute("data-mode", "idle")
    page.click("#openCamera")
    expect(viewer).to_have_attribute("data-mode", "live")
    assert page.evaluate("testCameras.tracks.at(-1).getSettings().deviceId") == "phone"
    page.evaluate("testCameras.unplug()")
    expect(viewer).to_have_attribute("data-mode", "idle")

    page.click("#openCamera")
    expect(viewer).to_have_attribute("data-mode", "live")
    expect(select.locator('[value="phone"]')).to_have_count(0)
    page.evaluate("testCameras.devices.phone = 'iPhone 14 相机'; testCameras.changed()")
    select.select_option("phone")
    expect(viewer).to_have_attribute("data-mode", "live")
    page.fill("#count", "1")
    page.locator("#count").blur()
    page.click("#recordBtn")
    expect(viewer).to_have_attribute("data-mode", "record")
    for control in (select, refresh):
        assert control.is_hidden() or control.is_disabled()
    expect(page.locator("#clock")).to_have_text("00:01")
    page.click("#recordBtn")
    expect(page.locator("#addFrames")).to_be_enabled(timeout=20000)
    # 手机输出绿色，电脑输出蓝色。检查录制并抽帧后的实际像素。
    pixel = page.locator("#samples img").evaluate("""async img => {
        await img.decode()
        const ctx = document.createElement('canvas').getContext('2d')
        ctx.drawImage(img,0,0)
        return Array.from(ctx.getImageData(32,32,1,1).data)
    }""")
    assert pixel[1] > 100 and pixel[2] < 30, pixel
    assert page.evaluate("testCameras.tracks.every(t=>t.readyState==='ended')")
    assert not errors, errors


if __name__ == "__main__":
    with sync_playwright() as playwright:
        with playwright.chromium.launch(headless=True, args=["--use-fake-device-for-media-stream"]) as browser:
            run(browser.new_page())
    print("模拟摄像头测试通过，覆盖授权、刷新、选中 iPhone、断开重连、录制锁定和抽帧来源。")
