import os
import shutil
import tempfile


class TempResourceManager:
    """Creates and safely cleans temporary resources under a single run directory."""

    def __init__(self):
        self.root_dir = os.path.abspath(tempfile.mkdtemp(prefix="lotares_run_"))
        self._paths = []

    def _is_under_root(self, path):
        abs_path = os.path.abspath(path)
        root = self.root_dir
        return abs_path == root or abs_path.startswith(root + os.sep)

    def track(self, path):
        abs_path = os.path.abspath(path)
        if not self._is_under_root(abs_path):
            raise ValueError(f"Refusing to track path outside temp root: {abs_path}")
        self._paths.append(abs_path)
        return abs_path

    def new_file(self, suffix="", prefix="tmp_"):
        path = tempfile.NamedTemporaryFile(
            suffix=suffix,
            prefix=prefix,
            dir=self.root_dir,
            delete=False,
        ).name
        return self.track(path)

    def new_dir(self, prefix="tmp_"):
        path = tempfile.mkdtemp(prefix=prefix, dir=self.root_dir)
        return self.track(path)

    def cleanup(self):
        for path in reversed(self._paths):
            if not self._is_under_root(path):
                continue
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            elif os.path.exists(path):
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
        shutil.rmtree(self.root_dir, ignore_errors=True)
