import pytest
from botocore.exceptions import ClientError

from pu import storage


class FakeClient:
    """Stands in for the bucket. Every download fails with the given error code."""

    def __init__(self, code):
        self.code = code

    def download_file(self, bucket, key, path):
        raise ClientError({"Error": {"Code": self.code}}, "GetObject")


def test_download_says_false_when_the_file_is_missing(monkeypatch):
    monkeypatch.setenv("R2_BUCKET", "test")
    monkeypatch.setattr(storage, "client", lambda: FakeClient("404"))
    assert storage.download("some/key.json", "unused") is False


def test_download_does_not_hide_other_errors(monkeypatch):
    # A wrong key must stop the run. If it looked like "file missing",
    # the script would redo finished seeds without telling anyone.
    monkeypatch.setenv("R2_BUCKET", "test")
    monkeypatch.setattr(storage, "client", lambda: FakeClient("403"))
    with pytest.raises(ClientError):
        storage.download("some/key.json", "unused")
