def manual_layers(layers, total, n):
    if (not isinstance(layers, list) or len(layers) != n or
            any(type(value) is not int or value < 1 for value in layers) or sum(layers) != total):
        raise ValueError(f"Expected {n} positive layer counts summing to {total}")
    return list(layers)
