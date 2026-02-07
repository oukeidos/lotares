import io
import logging
import unittest
from contextlib import redirect_stderr, redirect_stdout

from lotares.logging_config import configure_logging


class LoggingConfigTests(unittest.TestCase):
    def test_configure_logging_splits_stdout_and_stderr_by_level(self):
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        logger = logging.getLogger("lotares.test.logging")

        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            configure_logging()
            logger.info("info-message")
            logger.warning("warn-message")
            logger.error("error-message")

        out = stdout_buf.getvalue()
        err = stderr_buf.getvalue()
        self.assertIn("info-message", out)
        self.assertNotIn("warn-message", out)
        self.assertNotIn("error-message", out)
        self.assertIn("warn-message", err)
        self.assertIn("error-message", err)


if __name__ == "__main__":
    unittest.main()
