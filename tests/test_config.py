from embedding_ft.config import deep_merge, load_experiment_config


def test_deep_merge_nested_values():
    base = {"model": {"max_seq_length": 512, "name": "a"}, "train": {"lr": 1}}
    override = {"model": {"max_seq_length": 1024}}
    merged = deep_merge(base, override)
    assert merged["model"]["name"] == "a"
    assert merged["model"]["max_seq_length"] == 1024
    assert merged["train"]["lr"] == 1


def test_load_experiment_config_merges_references():
    config = load_experiment_config("configs/experiments/qwen3_jaqket_smoke.yaml")
    assert config["model"]["finetune_method"] == "lora"
    assert config["data"]["max_train_queries"] == 128
    assert config["runtime"]["name"] == "local_mps"
