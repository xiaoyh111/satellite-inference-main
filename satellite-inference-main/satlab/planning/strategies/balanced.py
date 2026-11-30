def balanced_layers(total, n):
    count, extra = divmod(total, n)
    layers = [count] * n
    for index in [*range(1, n-1), 0, n-1][:extra]:
        layers[index] += 1
    return layers
