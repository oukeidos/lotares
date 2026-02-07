import os


def validate_output_targets_preflight(output_targets):
    errors = []
    for label, path in output_targets:
        if not path:
            continue
        errors.extend(_collect_output_path_errors(label, path))
    if errors:
        joined = "\n".join([f"- {err}" for err in errors])
        raise ValueError(f"Invalid output targets:\n{joined}")


def validate_output_path(label, path):
    errors = _collect_output_path_errors(label, path)
    if errors:
        joined = "; ".join(errors)
        raise ValueError(f"Invalid output target: {joined}")


def _collect_output_path_errors(label, path):
    errors = []
    abs_path = os.path.abspath(path)
    parent_dir = os.path.dirname(abs_path) or os.getcwd()

    if os.path.isdir(abs_path):
        errors.append(f"{label}: path points to a directory, expected a file path ({abs_path})")
        return errors

    if not os.path.exists(parent_dir):
        errors.append(f"{label}: parent directory does not exist ({parent_dir})")
        return errors

    if not os.path.isdir(parent_dir):
        errors.append(f"{label}: parent path is not a directory ({parent_dir})")
        return errors

    if not os.access(parent_dir, os.W_OK):
        errors.append(f"{label}: parent directory is not writable ({parent_dir})")

    if os.path.exists(abs_path) and not os.access(abs_path, os.W_OK):
        errors.append(f"{label}: output file is not writable ({abs_path})")

    return errors
