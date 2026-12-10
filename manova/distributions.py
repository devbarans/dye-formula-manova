import math

_EPS = 1e-14
_MAX_ITER = 500


def regularized_beta(x, a, b):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(x, a, b) / a
    return 1.0 - front * _beta_continued_fraction(1.0 - x, b, a) / b


def _beta_continued_fraction(x, a, b):
    tiny = 1e-300
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    result = d
    for m in range(1, _MAX_ITER + 1):
        m2 = 2 * m
        numerator = m * (b - m) * x / ((a + m2 - 1.0) * (a + m2))
        d = 1.0 + numerator * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + numerator / c
        c = c if abs(c) > tiny else tiny
        result *= d * c
        numerator = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0))
        d = 1.0 + numerator * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + numerator / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        result *= delta
        if abs(delta - 1.0) < _EPS:
            return result
    raise ArithmeticError("incomplete beta did not converge")


def regularized_gamma_p(s, x):
    if x <= 0.0:
        return 0.0
    if x < s + 1.0:
        term = 1.0 / s
        total = term
        for n in range(1, _MAX_ITER + 1):
            term *= x / (s + n)
            total += term
            if abs(term) < abs(total) * _EPS:
                break
        return total * math.exp(-x + s * math.log(x) - math.lgamma(s))
    return 1.0 - _gamma_q_continued_fraction(s, x)


def _gamma_q_continued_fraction(s, x):
    tiny = 1e-300
    b = x + 1.0 - s
    c = 1.0 / tiny
    d = 1.0 / b
    result = d
    for i in range(1, _MAX_ITER + 1):
        an = -i * (i - s)
        b += 2.0
        d = an * d + b
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = b + an / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        result *= delta
        if abs(delta - 1.0) < _EPS:
            break
    return math.exp(-x + s * math.log(x) - math.lgamma(s)) * result


def f_cdf(x, df1, df2):
    if x <= 0.0:
        return 0.0
    return regularized_beta(df1 * x / (df1 * x + df2), df1 / 2.0, df2 / 2.0)


def f_sf(x, df1, df2):
    if x <= 0.0:
        return 1.0
    return regularized_beta(df2 / (df2 + df1 * x), df2 / 2.0, df1 / 2.0)


def t_cdf(x, df):
    tail = 0.5 * regularized_beta(df / (df + x * x), df / 2.0, 0.5)
    return 1.0 - tail if x >= 0 else tail


def chi2_cdf(x, df):
    return regularized_gamma_p(df / 2.0, x / 2.0)


def chi2_sf(x, df):
    return 1.0 - chi2_cdf(x, df)


def f_ppf(probability, df1, df2):
    return _invert(lambda x: f_cdf(x, df1, df2), probability, 0.0)


def t_ppf(probability, df):
    if probability == 0.5:
        return 0.0
    if probability < 0.5:
        return -t_ppf(1.0 - probability, df)
    return _invert(lambda x: t_cdf(x, df), probability, 0.0)


def chi2_ppf(probability, df):
    return _invert(lambda x: chi2_cdf(x, df), probability, 0.0)


def _invert(cdf, probability, lower):
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be in (0, 1)")
    upper = 1.0
    while cdf(upper) < probability:
        upper *= 2.0
    for _ in range(200):
        middle = (lower + upper) / 2.0
        if cdf(middle) < probability:
            lower = middle
        else:
            upper = middle
        if upper - lower < 1e-12 * max(1.0, upper):
            break
    return (lower + upper) / 2.0
