import json

from llm_bench.gpu import MemorySampler, parse_nvidia_smi, parse_rocm_smi


def test_parse_nvidia():
    gpus = parse_nvidia_smi("1024, 8192\n2048, 8192\n")
    assert gpus == [{"used_mib": 1024.0, "total_mib": 8192.0}, {"used_mib": 2048.0, "total_mib": 8192.0}]
    assert parse_nvidia_smi("garbage") == []


def test_parse_rocm_json_fixture():
    # Shape modelled on `rocm-smi --showmeminfo vram --json`; key names differ across versions.
    text = json.dumps({"card0": {"VRAM Total Memory (B)": str(192 * 1024**3),
                                 "VRAM Total Used Memory (B)": str(10 * 1024**3)}})
    gpus = parse_rocm_smi(text)
    assert len(gpus) == 1
    assert gpus[0]["total_mib"] == 192 * 1024
    assert gpus[0]["used_mib"] == 10 * 1024
    assert parse_rocm_smi("not json") == []


def test_parse_rocm_skips_leading_warnings():
    payload = json.dumps({"card0": {"VRAM Total Memory (B)": str(24 * 1024**3),
                                    "VRAM Total Used Memory (B)": str(2 * 1024**3)}})
    text = "WARNING: AMD GPU device(s) is/are in a low-power state. Check power control/runtime_status\n\n" + payload
    gpus = parse_rocm_smi(text)
    assert gpus == [{"used_mib": 2 * 1024, "total_mib": 24 * 1024}]


def test_parse_rocm_rejects_non_object_json():
    assert parse_rocm_smi("[1, 2, 3]") == []
    assert parse_rocm_smi("") == []
    assert parse_rocm_smi("{truncated") == []


def test_sampler_tracks_peak():
    readings = iter([[{"used_mib": 100, "total_mib": 1000}], [{"used_mib": 700, "total_mib": 1000}],
                     [{"used_mib": 300, "total_mib": 1000}]])
    last = [{"used_mib": 300, "total_mib": 1000}]

    def reader():
        nonlocal last
        try:
            last = next(readings)
        except StopIteration:
            pass
        return last

    s = MemorySampler(interval=0.01, backend="nvidia-smi", reader=reader)
    s.start()
    import time
    time.sleep(0.1)
    info = s.stop()
    assert info["peak_used_mib"] == 700.0 and info["total_mib"] == 1000.0
