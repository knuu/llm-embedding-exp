from __future__ import annotations

from pathlib import Path
from typing import Any

from embedding_ft.config import LoraConfig
from embedding_ft.models import peft_lora


class SaveRecorder:
    def __init__(self, name: str) -> None:
        self.name = name
        self.saved_paths: list[str] = []

    def save_pretrained(self, output_dir: str) -> None:
        self.saved_paths.append(output_dir)


class FakeTransformerModule:
    def __init__(self) -> None:
        self.model = SaveRecorder("model")
        self.auto_model = SaveRecorder("auto_model")


class FakeSentenceTransformer:
    def __init__(self, module: FakeTransformerModule) -> None:
        self.module = module

    def __getitem__(self, index: int) -> FakeTransformerModule:
        if index != 0:
            raise IndexError(index)
        return self.module


def test_apply_lora_replaces_transformer_model(monkeypatch: Any) -> None:
    module = FakeTransformerModule()
    wrapped_model = SaveRecorder("wrapped")

    def fake_get_peft_model(base_model: SaveRecorder, _: Any) -> SaveRecorder:
        assert base_model is module.model
        return wrapped_model

    monkeypatch.setattr(peft_lora, "get_peft_model", fake_get_peft_model)

    peft_lora.apply_lora(
        FakeSentenceTransformer(module),  # type: ignore[arg-type]
        LoraConfig(r=1, alpha=1, dropout=0.0, target_modules=["q_proj"]),
    )

    assert module.model is wrapped_model
    assert module.auto_model.name == "auto_model"


def test_load_lora_adapter_replaces_transformer_model(monkeypatch: Any, tmp_path: Path) -> None:
    module = FakeTransformerModule()
    wrapped_model = SaveRecorder("loaded")

    def fake_from_pretrained(base_model: SaveRecorder, adapter_path: str) -> SaveRecorder:
        assert base_model is module.model
        assert adapter_path == str(tmp_path)
        return wrapped_model

    monkeypatch.setattr(peft_lora.PeftModel, "from_pretrained", fake_from_pretrained)

    peft_lora.load_lora_adapter(FakeSentenceTransformer(module), str(tmp_path))  # type: ignore[arg-type]

    assert module.model is wrapped_model
    assert module.auto_model.name == "auto_model"


def test_save_lora_adapter_uses_transformer_model(tmp_path: Path) -> None:
    module = FakeTransformerModule()

    peft_lora.save_lora_adapter(FakeSentenceTransformer(module), str(tmp_path))  # type: ignore[arg-type]

    assert module.model.saved_paths == [str(tmp_path)]
    assert module.auto_model.saved_paths == []
