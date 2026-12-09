import math


def integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def number(value, name, minimum=0):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"Invalid {name}: {value!r}")
    return value

def satellite_count(value):
    count = integer(value, "satellite_count", 2)
    if count > 8192:
        raise ValueError("Satellite IDs exceed the 10.251.0.0/16 loopback address range")
    return count
