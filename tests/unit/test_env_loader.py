def test_env_loader_masks_secrets(tmp_path):
    from tradingagent.adapters.config.env_loader import load_env, mask_secrets

    (tmp_path / ".env").write_text("TELEGRAM_BOT_TOKEN=secret123\nAPP_PUBLIC=value")
    env = load_env(tmp_path)
    masked = mask_secrets(env)
    assert masked["TELEGRAM_BOT_TOKEN"] == "***"
    assert masked["APP_PUBLIC"] == "value"
