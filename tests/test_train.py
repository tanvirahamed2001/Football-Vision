from types import SimpleNamespace

import pytest

from src import train
from src.train import build_train_kwargs, extract_metrics, is_cuda_device, main, parse_args

EXAMPLE = [
    "--data", "/data/data.yaml", "--model", "yolo11m.pt", "--imgsz", "1280",
    "--epochs", "50", "--batch", "8", "--project", "outputs/train", "--name", "football_1280",
]


def test_parse_args_example_command():
    args = parse_args(EXAMPLE)
    assert args.data == "/data/data.yaml"
    assert (args.model, args.imgsz, args.epochs, args.batch) == ("yolo11m.pt", 1280, 50, 8)
    assert (args.project, args.name, args.device) == ("outputs/train", "football_1280", None)


def test_parse_args_defaults_and_required_data():
    args = parse_args(["--data", "d.yaml"])
    assert (args.model, args.imgsz, args.epochs, args.batch) == ("yolo11m.pt", 1280, 50, 8)
    with pytest.raises(SystemExit):
        parse_args([])


def test_device_defaults_to_get_device_without_amp(monkeypatch):
    monkeypatch.setattr(train, "get_device", lambda: "mps")
    kwargs = build_train_kwargs(parse_args(EXAMPLE))
    assert kwargs["device"] == "mps" and kwargs["amp"] is False
    assert kwargs["data"] == "/data/data.yaml" and kwargs["imgsz"] == 1280


@pytest.mark.parametrize(
    "device, amp", [("0", True), ("0,1", True), ("cuda", True), ("cuda:1", True), ("cpu", False), ("mps", False)]
)
def test_device_override_enables_amp_only_on_cuda(device, amp):
    kwargs = build_train_kwargs(parse_args(EXAMPLE + ["--device", device]))
    assert kwargs["device"] == device and kwargs["amp"] is amp
    assert is_cuda_device(device) is amp


def test_extract_metrics_prefers_results_dict_and_falls_back_to_trainer():
    rd = {"metrics/mAP50(B)": 0.81, "metrics/mAP50-95(B)": 0.52, "fitness": 0.55}
    assert extract_metrics(SimpleNamespace(results_dict=rd), None) == {"mAP50": 0.81, "mAP50-95": 0.52}
    trainer = SimpleNamespace(metrics={"metrics/precision(B)": 0.9, "metrics/recall(B)": 0.7})
    assert extract_metrics(None, trainer) == {"precision": 0.9, "recall": 0.7}
    assert extract_metrics(None, None) == {}


def test_main_missing_data_exits_cleanly(tmp_path, capsys):
    assert main(["--data", str(tmp_path / "missing.yaml")]) == 1
    assert "dataset YAML not found" in capsys.readouterr().err


def test_main_runs_training_with_built_kwargs_and_reports_best(tmp_path, monkeypatch, capsys):
    data = tmp_path / "data.yaml"
    data.write_text("names: [ball, goalkeeper, player, referee]\n")
    calls = {}

    class FakeYOLO:
        def __init__(self, weights):
            calls["weights"] = weights

        def train(self, **kwargs):
            calls["train"] = kwargs
            self.trainer = SimpleNamespace(best=str(tmp_path / "run" / "weights" / "best.pt"))
            return SimpleNamespace(results_dict={"metrics/mAP50(B)": 0.75, "metrics/mAP50-95(B)": 0.5})

    monkeypatch.setattr("ultralytics.YOLO", FakeYOLO)
    assert main(["--data", str(data), "--device", "cpu", "--epochs", "1"]) == 0

    assert calls["weights"] == "yolo11m.pt"
    assert calls["train"]["epochs"] == 1 and calls["train"]["device"] == "cpu"
    assert calls["train"]["amp"] is False
    out = capsys.readouterr().out
    assert "best.pt:" in out and str(tmp_path / "run" / "weights" / "best.pt") in out
    assert "val mAP50: 0.7500" in out and "val mAP50-95: 0.5000" in out


def test_project_is_made_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    kwargs = build_train_kwargs(parse_args(["--data", "d.yaml", "--project", "outputs/train"]))
    assert kwargs["project"] == str(tmp_path.resolve() / "outputs" / "train")
