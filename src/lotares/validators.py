import argparse


def argparse_int_ge(min_value):
    def _validator(value):
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            raise argparse.ArgumentTypeError(f"must be an integer (got: {value})")
        if parsed < min_value:
            raise argparse.ArgumentTypeError(f"must be >= {min_value} (got: {parsed})")
        return parsed
    return _validator


def argparse_float_gt(min_value):
    def _validator(value):
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            raise argparse.ArgumentTypeError(f"must be a number (got: {value})")
        if parsed <= min_value:
            raise argparse.ArgumentTypeError(f"must be > {min_value} (got: {parsed})")
        return parsed
    return _validator


def argparse_optional_int_ge(min_value):
    def _validator(value):
        if value is None:
            return None
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            raise argparse.ArgumentTypeError(f"must be an integer (got: {value})")
        if parsed < min_value:
            raise argparse.ArgumentTypeError(f"must be >= {min_value} (got: {parsed})")
        return parsed
    return _validator


def argparse_positive_int(value):
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"must be an integer (got: {value})")
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1 (got: {parsed})")
    return parsed


def require_positive_int(name, value):
    if value < 1:
        raise ValueError(f"{name} must be >= 1 (got: {value})")


def require_int_ge(name, value, min_value):
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got: {value})")


def require_float_gt(name, value, min_value):
    if value <= min_value:
        raise ValueError(f"{name} must be > {min_value} (got: {value})")


def require_optional_int_ge(name, value, min_value):
    if value is None:
        return
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got: {value})")
