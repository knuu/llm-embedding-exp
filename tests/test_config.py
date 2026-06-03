from embedding_ft.config import RawConfig, deep_merge, load_experiment_config, require_mapping


def test_deep_merge_nested_values():
    base: RawConfig = {"model": {"max_seq_length": 512, "name": "a"}, "train": {"lr": 1}}
    override: RawConfig = {"model": {"max_seq_length": 1024}}
    merged = deep_merge(base, override)
    model = require_mapping(merged["model"], context="model")
    train = require_mapping(merged["train"], context="train")
    assert model["name"] == "a"
    assert model["max_seq_length"] == 1024
    assert train["lr"] == 1


def test_load_experiment_config_merges_references():
    config = load_experiment_config("configs/experiments/qwen3_jaqket_smoke.yaml")
    assert config.model.finetune_method == "lora"
    assert config.data.max_train_queries == 128
    assert config.runtime.name == "local_mps"
