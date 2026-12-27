"""Download for the `import_*_inputs.py` scripts, with retries on a temporary failure."""

import http.client
import time
import urllib.error
import urllib.request

# Seconds before the second, third and fourth attempts.
WAITS = (3, 10, 30)


def fetch(url):
    """The bytes at `url`. HTTP 429 and 5xx and connection errors are retried;
    any other HTTP status fails at once."""
    for wait in (*WAITS, None):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if wait is None or not (error.code == 429 or error.code >= 500):
                raise
            reason = error
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError) as error:
            if wait is None:
                raise
            reason = error
        print(f"{url}: {reason}; retrying in {wait} s")
        time.sleep(wait)
