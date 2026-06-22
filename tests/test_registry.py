from model_registry import ModelRegistry


def test_first_model_activates(tmp_path):
    reg = ModelRegistry(str(tmp_path / "registry.json"))
    activated, msg = reg.propose("value", "a.pt", metric=-0.5)
    assert activated
    assert reg.get_active("value").path == "a.pt"


def test_better_model_replaces(tmp_path):
    reg = ModelRegistry(str(tmp_path / "registry.json"))
    reg.propose("value", "a.pt", metric=-0.5)
    activated, msg = reg.propose("value", "b.pt", metric=-0.2)  # higher = better
    assert activated
    assert reg.get_active("value").path == "b.pt"


def test_worse_model_rejected_keeps_old(tmp_path):
    reg = ModelRegistry(str(tmp_path / "registry.json"))
    reg.propose("value", "a.pt", metric=-0.2)
    activated, msg = reg.propose("value", "b.pt", metric=-0.9)  # worse
    assert not activated
    assert reg.get_active("value").path == "a.pt"
    assert "rejected" in msg


def test_history_records_rejected(tmp_path):
    reg = ModelRegistry(str(tmp_path / "registry.json"))
    reg.propose("value", "a.pt", metric=-0.2)
    reg.propose("value", "b.pt", metric=-0.9)
    assert reg.last_validation_message().startswith("rejected")


def test_registry_persists(tmp_path):
    path = str(tmp_path / "registry.json")
    reg = ModelRegistry(path)
    reg.propose("value", "a.pt", metric=-0.2)
    reloaded = ModelRegistry(path)
    assert reloaded.get_active("value").path == "a.pt"
