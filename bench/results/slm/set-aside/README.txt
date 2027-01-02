locomo-openai-agents-server-was-off: 02:33 to 02:43 UTC, Jan 2. The tester restarted the model server while this row ran, and the
server stayed off: 99 of 100 questions got "server is shutting down". A fault of the test set-up, not of the harness, so the row
was run again from the start. The rows after it (full-context, no-memory, three learned ones) stopped within 2 seconds for the same reason and
wrote nothing.
