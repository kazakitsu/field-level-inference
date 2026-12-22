"""Exception types shared by every layer of fli."""


class ConfigError(ValueError):
    """Invalid input: the message names the key, the value and how to fix it."""


class UnsupportedError(ConfigError):
    """Valid input for the legacy code that fli does not implement yet."""
