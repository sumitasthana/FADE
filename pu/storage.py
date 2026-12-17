"""Save and fetch result files in the Cloudflare R2 bucket.

R2 speaks the same protocol as Amazon S3, so we use boto3, the standard
S3 client. The four settings come from the environment:
R2_ENDPOINT, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET.
A missing setting raises a KeyError that names it.
"""

import os

import boto3
from botocore.exceptions import ClientError


def client():
    return boto3.client(
        "s3",
        endpoint_url=os.environ["R2_ENDPOINT"],
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )


def upload(path, key):
    """Copy the local file `path` into the bucket under the name `key`."""
    client().upload_file(str(path), os.environ["R2_BUCKET"], key)


def download(key, path):
    """Copy `key` from the bucket to the local file `path`.

    Return True if the file was there, False if the bucket has no such file.
    Any other problem, for example a wrong key, is raised and not hidden.
    """
    try:
        client().download_file(os.environ["R2_BUCKET"], key, str(path))
        return True
    except ClientError as error:
        if error.response["Error"]["Code"] in ("404", "NoSuchKey"):
            return False
        raise
