import base64
import json
from json import dumps
import numpy as np
import os
import pytest
import time
from unittest.mock import Mock, patch

import sys
sys.path.append('../vitallens-python')

import vitallens_core as vc
from vitallens.client import VitalLens, Method

def mock_resolve(*args, **kwargs):
  return vc.SessionConfig(
    model_name="vitallens-2.0",
    supported_vitals=["heart_rate", "respiratory_rate"],
    return_waveforms=["ppg_waveform", "respiratory_waveform"],
    fps_target=30.0,
    input_size=40,
    n_inputs=5,
    roi_method="upper_body_cropped"
  )

def mock_post(self, url, headers, json, **kwargs):
  """Return a 60 bpm pulse and a 15 bpm respiration for the frames that were sent."""
  n = len(base64.b64decode(json["video"])) // (40 * 40 * 3)
  t = np.arange(n) / 30.0
  body = {
    "waveforms": {
      "ppg_waveform": {"data": np.sin(2 * np.pi * 1.0 * t).tolist(), "confidence": [1.0] * n},
      "respiratory_waveform": {"data": np.sin(2 * np.pi * 0.25 * t).tolist(), "confidence": [1.0] * n}
    },
    "face": {"confidence": [1.0] * n},
    "model_used": "vitallens-2.0"
  }
  return Mock(status_code=200, text=dumps(body))

@pytest.mark.parametrize("method_arg", [Method.VITALLENS, "vitallens", "vitallens-2.0"])
@pytest.mark.parametrize("detect_faces", [True, False])
@pytest.mark.parametrize("file", [True, False])
@pytest.mark.parametrize("export", [True, False])
@patch("vitallens.api._resolve_model_config", new=mock_resolve)
@patch("requests.Session.post", new=mock_post)
def test_VitalLens(request, method_arg, detect_faces, file, export):
  vl = VitalLens(method=method_arg, api_key="fake", detect_faces=detect_faces, export_to_json=export)
  if file:
    test_video_path = request.getfixturevalue('test_video_path')
    result = vl(test_video_path, faces = None if detect_faces else [247, 57, 440, 334], export_filename="test")
  else:
    test_video_ndarray = request.getfixturevalue('test_video_ndarray')
    test_video_fps = request.getfixturevalue('test_video_fps')
    result = vl(test_video_ndarray, fps=test_video_fps, faces = None if detect_faces else [247, 57, 440, 334], export_filename="test")
  assert len(result) == 1
  assert np.asarray(result[0]['face']['coordinates']).shape == (630, 4)
  assert np.asarray(result[0]['face']['confidence']).shape == (630,)
  assert np.asarray(result[0]['waveforms']['ppg_waveform']['data']).shape == (630,)
  assert np.asarray(result[0]['waveforms']['ppg_waveform']['confidence']).shape == (630,)
  np.testing.assert_allclose(result[0]['vitals']['heart_rate']['value'], 60, atol=10)
  np.testing.assert_allclose(result[0]['vitals']['heart_rate']['confidence'], 1.0, atol=1e-3)
  assert result[0]['core_version'] == vc.core_version()
  assert result[0]['model_used'] == 'vitallens-2.0'
  if export:
    test_json_path = os.path.join("test.json")
    assert os.path.exists(test_json_path)
    with open(test_json_path, 'r') as f:
      data = json.load(f)
    assert np.asarray(data[0]['face']['coordinates']).shape == (630, 4)
    assert np.asarray(data[0]['face']['confidence']).shape == (630,)
    assert np.asarray(data[0]['waveforms']['ppg_waveform']['data']).shape == (630,)
    assert np.asarray(data[0]['waveforms']['ppg_waveform']['confidence']).shape == (630,)
    np.testing.assert_allclose(data[0]['vitals']['heart_rate']['value'], 60, atol=10)
    np.testing.assert_allclose(data[0]['vitals']['heart_rate']['confidence'], 1.0, atol=1e-3)
    os.remove(test_json_path)

@pytest.mark.parametrize("method_arg", ["g", "chrom", "pos"])
def test_VitalLens_removed_methods(method_arg):
  with pytest.raises(ValueError, match="has been removed"):
    VitalLens(method=method_arg)

def test_VitalLens_unknown_method():
  with pytest.raises(ValueError, match="Unknown method"):
    VitalLens(method="unknown")

# The CI jobs share one dev API key and its rate limit. The heavy real-API tests (many requests in a
# short time) therefore run in one CI job only, which sets VITALLENS_HEAVY_E2E. Set it locally to run them.
heavy_e2e = pytest.mark.skipif(not os.getenv("VITALLENS_HEAVY_E2E"), reason="Set VITALLENS_HEAVY_E2E=1 to run heavy real-API tests")

@pytest.mark.integration
def test_VitalLens_API(request):
  api_key = request.getfixturevalue('test_dev_api_key')
  vl = VitalLens(method=Method.VITALLENS, api_key=api_key, detect_faces=True, export_to_json=False)
  test_video_ndarray = request.getfixturevalue('test_video_ndarray')
  test_video_fps = request.getfixturevalue('test_video_fps')
  result = vl(test_video_ndarray, fps=test_video_fps, faces=None, export_filename="test")
  assert len(result) == 1
  assert np.asarray(result[0]['face']['coordinates']).shape == (630, 4)
  assert np.asarray(result[0]['waveforms']['ppg_waveform']['data']).shape == (630,)
  assert np.asarray(result[0]['waveforms']['ppg_waveform']['confidence']).shape == (630,)
  assert np.asarray(result[0]['waveforms']['respiratory_waveform']['data']).shape == (630,)
  assert np.asarray(result[0]['waveforms']['respiratory_waveform']['confidence']).shape == (630,)
  assert 'hrv_sdnn' in result[0]['vitals']
  assert 'hrv_rmssd' in result[0]['vitals']
  # HR and HRV reference values from the contact PPG in examples/sample_vitals_2.csv
  np.testing.assert_allclose(result[0]['vitals']['heart_rate']['value'], 60.4, atol=0.5)
  np.testing.assert_allclose(result[0]['vitals']['heart_rate']['confidence'], 1.0, atol=0.1)
  np.testing.assert_allclose(result[0]['vitals']['respiratory_rate']['value'], 13, atol=1.0)
  np.testing.assert_allclose(result[0]['vitals']['respiratory_rate']['confidence'], 1.0, atol=0.1)
  supports_hrv = result[0].get('model_used', '') == 'vitallens-2.0'
  if supports_hrv:
    np.testing.assert_allclose(result[0]['vitals']['hrv_sdnn']['value'], 62, atol=10)
    np.testing.assert_allclose(result[0]['vitals']['hrv_rmssd']['value'], 54, atol=10)
  assert not os.path.exists("test.json")

@pytest.mark.integration
@heavy_e2e
def test_VitalLens_API_stream(request):
  """Streams a video through the real API: frames in, results out, with state carried across requests."""
  api_key = request.getfixturevalue('test_dev_api_key')
  test_video_ndarray = request.getfixturevalue('test_video_ndarray')
  test_video_fps = request.getfixturevalue('test_video_fps')
  test_video_faces = request.getfixturevalue('test_video_faces')
  vl = VitalLens(method=Method.VITALLENS, api_key=api_key, export_to_json=False)
  results = []
  n_frames = 360  # 12 s: enough for a heart rate
  with vl.stream() as session:
    for i in range(n_frames):
      # Paced like a camera: the stream buffer drops frames if they arrive faster than the API can take them
      session.push(test_video_ndarray[i], timestamp=i / test_video_fps, face=test_video_faces[i])
      time.sleep(1 / test_video_fps)
    # Collect what the background thread processed, until it has gone quiet
    while True:
      result = session.get_result(block=True, timeout=20)
      if result is None:
        break
      results.extend(result)
  assert len(results) > 0
  n_samples = sum(len(r['waveforms']['ppg_waveform']['data']) for r in results if 'ppg_waveform' in r['waveforms'])
  assert n_samples > 0.6 * n_frames
  with_hr = [r for r in results if 'heart_rate' in r['vitals']]
  assert len(with_hr) > 0
  np.testing.assert_allclose(with_hr[-1]['vitals']['heart_rate']['value'], 60, atol=10)

def test_VitalLens_proxies():
  """Test that proxies are passed down correctly."""
  proxies = {"https": "http://10.10.1.10:3128"}
  with patch('vitallens.client.VitalLensRPPGMethod') as MockRPPG:
    _ = VitalLens(method="vitallens-2.0", api_key="test", proxies=proxies)
    MockRPPG.assert_called_with(
      api_key="test",
      requested_model_name="vitallens-2.0",
      proxies=proxies
    )

def test_VitalLens_auth_offloading():
  """Test initialization without API key (for proxy auth offloading)."""
  proxies = {"https": "http://auth-proxy:8080"}
  with patch('vitallens.client.VitalLensRPPGMethod') as MockRPPG:
    _ = VitalLens(method="vitallens", api_key=None, proxies=proxies)
    MockRPPG.assert_called_with(
      api_key=None,
      requested_model_name="vitallens",
      proxies=proxies
    )