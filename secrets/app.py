import os

from beam import function


@function(secrets=["FOO"])
def handler():
    # Check the injected value without returning the secret to the caller.
    return bool(os.environ["FOO"])


if __name__ == "__main__":
    if not handler.remote():
        raise RuntimeError("Expected a nonempty FOO secret")
    print("Secret loaded")
