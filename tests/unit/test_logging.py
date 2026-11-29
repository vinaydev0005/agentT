def test_logging_redacts_secrets(capsys):
    import logging

    from tradingagent.adapters.logging.setup import setup_logging

    setup_logging(env={"TELEGRAM_BOT_TOKEN": "secret123", "PUBLIC": "value"})
    logger = logging.getLogger("test")
    logger.info("Token is TELEGRAM_BOT_TOKEN")
    captured = capsys.readouterr().out
    assert "secret123" not in captured
    assert "***" in captured
