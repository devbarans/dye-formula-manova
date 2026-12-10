def zeros(rows, cols):
    return [[0.0] * cols for _ in range(rows)]


def identity(size):
    result = zeros(size, size)
    for i in range(size):
        result[i][i] = 1.0
    return result


def copy(matrix):
    return [list(row) for row in matrix]


def shape(matrix):
    return len(matrix), len(matrix[0])


def transpose(matrix):
    rows, cols = shape(matrix)
    return [[matrix[i][j] for i in range(rows)] for j in range(cols)]


def add(a, b):
    _require_same_shape(a, b)
    return [[x + y for x, y in zip(row_a, row_b)] for row_a, row_b in zip(a, b)]


def subtract(a, b):
    _require_same_shape(a, b)
    return [[x - y for x, y in zip(row_a, row_b)] for row_a, row_b in zip(a, b)]


def scale(matrix, factor):
    return [[value * factor for value in row] for row in matrix]


def multiply(a, b):
    rows_a, cols_a = shape(a)
    rows_b, cols_b = shape(b)
    if cols_a != rows_b:
        raise ValueError(f"cannot multiply {rows_a}x{cols_a} by {rows_b}x{cols_b}")
    return [
        [sum(a[i][k] * b[k][j] for k in range(cols_a)) for j in range(cols_b)]
        for i in range(rows_a)
    ]


def outer(u, v):
    return [[x * y for y in v] for x in u]


def trace(matrix):
    _require_square(matrix)
    return sum(matrix[i][i] for i in range(len(matrix)))


def determinant(matrix):
    _require_square(matrix)
    work = copy(matrix)
    size = len(work)
    det = 1.0
    for col in range(size):
        pivot = max(range(col, size), key=lambda r: abs(work[r][col]))
        if work[pivot][col] == 0:
            return 0.0
        if pivot != col:
            work[col], work[pivot] = work[pivot], work[col]
            det = -det
        det *= work[col][col]
        for row in range(col + 1, size):
            factor = work[row][col] / work[col][col]
            for k in range(col, size):
                work[row][k] -= factor * work[col][k]
    return det


def inverse(matrix):
    _require_square(matrix)
    size = len(matrix)
    work = [list(row) + unit for row, unit in zip(matrix, identity(size))]
    for col in range(size):
        pivot = max(range(col, size), key=lambda r: abs(work[r][col]))
        if abs(work[pivot][col]) < 1e-12:
            raise ValueError("matrix is singular")
        work[col], work[pivot] = work[pivot], work[col]
        pivot_value = work[col][col]
        work[col] = [value / pivot_value for value in work[col]]
        for row in range(size):
            if row != col:
                factor = work[row][col]
                work[row] = [x - factor * y for x, y in zip(work[row], work[col])]
    return [row[size:] for row in work]


def _require_square(matrix):
    rows, cols = shape(matrix)
    if rows != cols:
        raise ValueError(f"expected a square matrix, got {rows}x{cols}")


def _require_same_shape(a, b):
    if shape(a) != shape(b):
        raise ValueError(f"shape mismatch: {shape(a)} vs {shape(b)}")
