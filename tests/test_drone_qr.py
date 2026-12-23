from types import SimpleNamespace
from unittest.mock import Mock

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from core.config_loader import load_settings
from vision.drone_qr import DroneQR, checked_quad, warp
from vision.qr_scanner import QRScanner, trace_decode

CFG = load_settings().vision


@pytest.mark.parametrize("points", [
    [], [[1,1]]*4, [[0,0],[5,5],[10,10],[15,15]],
    [[0,0],[90,0],[90,90],[-1,5]], [[np.nan,0],[40,0],[40,40],[0,40]],
])
def test_invalid(points):
    assert checked_quad(points,(100,100)) is None


def test_order_and_quiet_zone():
    q = checked_quad([[80,80],[5,5],[10,90],[90,10]],(100,100))
    assert q.tolist() == [[5,5],[90,10],[80,80],[10,90]]
    result = warp(np.zeros((100,100),np.uint8),q)
    assert result[180,180] == 0 and result[:52].min() == 255


def test_ambiguous_boxes_and_bad_image():
    worker = DroneQR(CFG, QRScanner(CFG))
    worker.locator = Mock()
    worker.locator.detect.return_value = [object(),object()]
    with trace_decode() as trace:
        assert worker.scan(None,trace,{}) is None
        assert worker.scan(np.zeros((100,100),np.uint8),trace,{}) is None
        assert trace.conflict


@pytest.mark.parametrize("payload", ["09","BAD"])
def test_localize_warp_and_read(payload):
    if not hasattr(cv2,"QRCodeEncoder_create"):
        pytest.skip("OpenCV encoder unavailable")
    scanner = QRScanner(CFG)
    real = scanner.scan_frame
    scanner.scan_frame = lambda image, **kw: None if image.shape==(320,320) else real(image,**kw)
    worker = DroneQR(CFG,scanner)
    worker.locator = Mock()
    worker.locator.detect.return_value = [SimpleNamespace(bbox=(97,97,126,126),confidence=.82)]
    image = np.full((320,320),255,np.uint8)
    code = cv2.QRCodeEncoder_create().encode(payload)[2:-2,2:-2]
    image[97:223,97:223] = cv2.resize(code,(126,126),interpolation=cv2.INTER_NEAREST)
    stats = {}
    with trace_decode(1000) as trace:
        result = worker.scan(image,trace,stats)
    assert result.payload == payload and stats["stage"] == "rectified"
    assert abs(stats["short_px"]-126)<4
    assert min(x for x,y in result.polygon)>90
    assert trace.warped.shape == (360,360)


def test_deadline_does_not_start_detector():
    worker = DroneQR(CFG,QRScanner(CFG))
    with trace_decode(0) as trace:
        assert worker.scan(np.zeros((320,320),np.uint8),trace,{}) is None
        assert trace.expired and worker.locator is None


def test_motion_restoration_bounded():
    from vision.drone_qr import restore_motion
    image = np.full((91,107),180,np.uint8)
    image[20:60,20:60] = 0
    blurred = cv2.blur(image,(7,1))
    with trace_decode(2000) as trace:
        outputs = list(restore_motion(blurred,trace))
        assert len(outputs) == 38
        assert any(tag == "line_0_3" for tag,_ in outputs)
        restored = dict(outputs)["line_3_0"]
        assert cv2.norm(restored,image,cv2.NORM_L1) < cv2.norm(blurred,image,cv2.NORM_L1)
        assert all(x.shape == blurred.shape and x.dtype == np.uint8 for _,x in outputs)
        assert not list(restore_motion(np.zeros((500,500),np.uint8),trace))


def test_capture_annotations_and_split_guard(tmp_path):
    import csv
    import json
    from tools.qr_training.field_dataset import build
    index = tmp_path/"field.csv"
    rows = []
    for i in range(3):
        name = f"{i}.png"
        assert cv2.imwrite(str(tmp_path/name), np.full((120,180),i,np.uint8))
        rows.append(dict(image_path=name, width=180, height=120, frame_id=i, session_id=f"s{i}",
                         stream="main_y", capture_time_ns=10+i, print_id=f"p{i}", qr_visible=1,
                         quality="good", blur="none", payload="09",
                         corners="[[10,10],[60,10],[60,60],[10,60]]"))

    def write():
        with index.open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write()
    assert build(index,tmp_path/"valid","qr") == {"train":1,"test":1,"val":1}
    assert json.loads((tmp_path/"valid/truth.json").read_text())[0]["short_px"] == 50
    rows[0]["print_id"] = "p1"
    write()
    with pytest.raises(ValueError,match="print leakage"):
        build(index,tmp_path/"invalid","qr")
