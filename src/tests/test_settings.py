"""Check that the query model and the eval judge model are read from the environment."""

from app.config.settings import Settings


def test_settings_read_values_from_env_file(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_JUDGE_MODEL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_JUDGE_MODEL=file-judge\nPOSTGRES_PASSWORD=ignored\n")

    settings = Settings(_env_file=env_file)

    assert settings.gemini_judge_model == "file-judge"
