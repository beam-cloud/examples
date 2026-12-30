# Using a workspace secret

Create a secret named `FOO` in the workspace where you run the example. This command uses a sample value.

```sh
beam secret create FOO bar
python app.py
```

The function reads `FOO` from its environment and returns whether it has a value. The example prints `Secret loaded` on success and keeps the secret out of the response and logs.

```python
import os

from beam import function


@function(secrets=["FOO"])
def handler():
    return bool(os.environ["FOO"])
```
