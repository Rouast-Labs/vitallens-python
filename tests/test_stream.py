import numpy as np
import time
import vitallens_core as vc
from vitallens.stream import FrameBuffer, InferenceContext, BufferManager, StreamSession

class DummyStreamRPPG:
  def __init__(self):
    self.session_config = vc.SessionConfig(
        model_name="dummy",
        supported_vitals=["heart_rate"],
        return_waveforms=["ppg_waveform"],
        fps_target=30.0,
        input_size=10,
        n_inputs=1,
        roi_method="face"
    )
    self.roi_method = self.session_config.roi_method
    self.fps_target = self.session_config.fps_target
    self.input_size = self.session_config.input_size
    self.model_used = None

  def infer_stream(self, frames: np.ndarray, fps: float, state=None):
    assert frames.shape[1:] == (10, 10, 3)
    sig = np.mean(frames, axis=(1, 2, 3))
    return {'ppg_waveform': sig}, {'ppg_waveform': np.ones_like(sig)}, np.ones_like(sig), None

def test_frame_buffer():
  roi = vc.Rect(x=0.0, y=0.0, width=10.0, height=10.0)
  buf = FrameBuffer(buffer_id="test_id", roi=roi, max_capacity=5, timestamp=1.0)
  for i in range(7):
    ctx = InferenceContext(timestamp=float(i), roi=roi, face_conf=1.0)
    buf.append(np.zeros((10, 10, 3)), ctx)
  assert buf.count == 5
  assert buf.last_seen == 6.0
  payload = buf.execute(take_count=3, keep_count=1)
  assert len(payload) == 3
  assert buf.count == 3

def test_buffer_manager():
  config = vc.SessionConfig(
    model_name="dummy",
    supported_vitals=[],
    fps_target=30.0,
    input_size=10,
    n_inputs=4,
    roi_method="face"
  )
  buf_config = vc.compute_buffer_config(config)
  manager = BufferManager(buf_config)
  roi = vc.Rect(x=0.0, y=0.0, width=10.0, height=10.0)
  buf_id = manager.register_target(roi, 1.0)
  assert buf_id is not None
  for i in range(16):
    ctx = InferenceContext(timestamp=float(i)/30.0, roi=roi, face_conf=1.0)
    manager.append(buf_id, np.zeros((10, 10, 3)), ctx)
  command = manager.poll()
  assert command is not None
  assert command.buffer_id == buf_id
  payload = manager.execute(command)
  assert payload is not None
  assert len(payload) == command.take_count

def test_stream_session():
  rppg = DummyStreamRPPG()
  with StreamSession(rppg_method=rppg, face_detector=None) as session:
    for i in range(25):
      frame = np.zeros((480, 640, 3), dtype=np.uint8)
      face = np.array([100, 100, 200, 200])
      session.push(frame, timestamp=float(i)/30.0, face=face)
    time.sleep(0.5)
    res = session.get_result(block=False)
    assert res is not None
    assert len(res) > 0
    assert 'vitals' in res[0]
    assert 'waveforms' in res[0]
    assert 'ppg_waveform' in res[0]['waveforms']
    assert res[0]['core_version'] == vc.core_version()
class SequenceFaceDetector:
  """Returns a face for the first `n_found` calls, then none."""
  def __init__(self, n_found):
    self.n_found = n_found
    self.calls = 0

  def __call__(self, inputs, n_frames, fps):
    self.calls += 1
    if self.calls <= self.n_found:
      return np.array([[[0.2, 0.2, 0.4, 0.4]]]), None
    return np.zeros((1, 0, 4)), None

def test_stream_session_keeps_face_through_short_miss():
  rppg = DummyStreamRPPG()
  detector = SequenceFaceDetector(n_found=1)
  with StreamSession(rppg_method=rppg, face_detector=detector, fdet_fs=2.0, face_hold_seconds=1.0) as session:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    session.push(frame, timestamp=0.0)
    assert session.current_face is not None
    session.push(frame, timestamp=0.5)
    assert detector.calls == 2
    assert session.current_face is not None
    assert session.current_roi_rust is not None

def test_stream_session_drops_face_after_hold_time():
  rppg = DummyStreamRPPG()
  detector = SequenceFaceDetector(n_found=1)
  with StreamSession(rppg_method=rppg, face_detector=detector, fdet_fs=2.0, face_hold_seconds=1.0) as session:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for t in (0.0, 0.5, 1.0):
      session.push(frame, timestamp=t)
    assert session.current_face is not None
    session.push(frame, timestamp=1.5)
    assert session.current_face is None
    assert session.current_roi_rust is None

def test_stream_session_updates_roi_when_face_moves():
  rppg = DummyStreamRPPG()
  with StreamSession(rppg_method=rppg, face_detector=None) as session:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    session.push(frame, timestamp=10.0, face=np.array([100, 100, 200, 200]))
    initial_roi = session.current_roi_rust
    assert (initial_roi.x, initial_roi.y, initial_roi.width, initial_roi.height) == (120.0, 110.0, 60.0, 80.0)

    session.push(frame, timestamp=10.1, face=np.array([300, 200, 400, 300]))
    updated_roi = session.current_roi_rust
    assert (updated_roi.x, updated_roi.y, updated_roi.width, updated_roi.height) == (320.0, 210.0, 60.0, 80.0)
    buffer_rois = [
      (roi.x, roi.y, roi.width, roi.height)
      for _, roi in session.buffer_manager.get_all_buffers()
    ]
    assert (320.0, 210.0, 60.0, 80.0) in buffer_rois

def test_stream_session_updates_roi_from_face_detector():
  detections = [
    np.array([[[100 / 640, 100 / 480, 200 / 640, 200 / 480]]]),
    np.array([[[300 / 640, 200 / 480, 400 / 640, 300 / 480]]]),
  ]
  calls = []

  def fake_detector(inputs, n_frames, fps):
    idx = len(calls)
    calls.append(idx)
    return detections[min(idx, len(detections) - 1)], None

  rppg = DummyStreamRPPG()
  with StreamSession(rppg_method=rppg, face_detector=fake_detector, fdet_fs=1.0) as session:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    session.push(frame, timestamp=10.0)
    roi1 = session.current_roi_rust
    assert (roi1.x, roi1.y, roi1.width, roi1.height) == (120.0, 110.0, 60.0, 80.0)

    session.push(frame, timestamp=11.0)
    roi2 = session.current_roi_rust
    assert (roi2.x, roi2.y, roi2.width, roi2.height) == (320.0, 210.0, 60.0, 80.0)
