# Task callbacks

Beam sends a POST request to the function's `callback_url` when the task finishes.

Run `python app.py` for a self-contained example. The function starts a one-request HTTP receiver on the loopback interface inside its container. It checks the status, the presence of the signature header, and the result payload before returning HTTP 204.

To use your own receiver, set `EXAMPLE_CALLBACK_URL` to its HTTPS URL before running the example. The receiver should verify the callback signature before trusting the payload.
