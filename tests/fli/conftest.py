"""Registration of the marker `slow` (deselect with -m "not slow")."""


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long statistical tests")
