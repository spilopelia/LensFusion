from . import utils


def main(*args, **kwargs):
    del args, kwargs
    def decorator(func):
        return func
    return decorator
