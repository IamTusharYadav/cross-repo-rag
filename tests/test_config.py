"""Settings end up in tracebacks and logs; the keys must not."""

from src.core.config import Settings


def test_api_keys_never_appear_in_the_settings_repr():
    names = ["QDRANT_API_KEY", "BEDROCK_API_KEY"]
    settings = Settings(_env_file=None, **{name: "s3cret" for name in names})
    assert settings.BEDROCK_API_KEY == "s3cret"
    # A plain bool, so a failure cannot print the repr it is checking.
    leaked = "s3cret" in repr(settings)
    assert not leaked
