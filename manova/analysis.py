import math
from dataclasses import dataclass
from itertools import combinations

from manova import distributions as dist
from manova import linalg


@dataclass
class ManovaResult:
    labels: list
    sizes: list
    means: list
    grand_mean: list
    group_covariances: list
    between: list
    within: list
    total: list
    pooled_covariance: list
    det_within: float
    det_total: float
    wilks: float
    f_statistic: float
    df1: float
    df2: float
    f_critical: float
    p_value: float
    bartlett_chi2: float
    bartlett_df: int
    chi2_critical: float
    bartlett_p_value: float
    alpha: float

    @property
    def p(self):
        return len(self.grand_mean)

    @property
    def g(self):
        return len(self.labels)

    @property
    def n_total(self):
        return sum(self.sizes)

    @property
    def reject_null(self):
        return self.f_statistic > self.f_critical


@dataclass
class UnivariateTest:
    variable: int
    between_ss: float
    within_ss: float
    f_statistic: float
    df1: int
    df2: int
    f_critical: float
    p_value: float

    @property
    def significant(self):
        return self.f_statistic > self.f_critical


@dataclass
class BonferroniInterval:
    first: str
    second: str
    variable: int
    difference: float
    half_width: float

    @property
    def lower(self):
        return self.difference - self.half_width

    @property
    def upper(self):
        return self.difference + self.half_width

    @property
    def significant(self):
        return self.lower > 0 or self.upper < 0


def mean_vector(observations):
    n = len(observations)
    return [sum(column) / n for column in zip(*observations)]


def sscp(observations, center):
    p = len(center)
    result = linalg.zeros(p, p)
    for row in observations:
        deviation = [x - c for x, c in zip(row, center)]
        result = linalg.add(result, linalg.outer(deviation, deviation))
    return result


def covariance(observations):
    return linalg.scale(sscp(observations, mean_vector(observations)), 1.0 / (len(observations) - 1))


def rao_f(wilks, p, g, n_total):
    df1 = p * (g - 1)
    denominator = p * p + (g - 1) ** 2 - 5
    s = math.sqrt((p * p * (g - 1) ** 2 - 4) / denominator) if denominator > 0 else 1.0
    w = n_total - 1 - (p + g) / 2.0
    df2 = w * s - df1 / 2.0 + 1.0
    root = wilks ** (1.0 / s)
    return (1.0 - root) / root * df2 / df1, df1, df2


def run_manova(groups, alpha=0.05):
    labels = list(groups)
    samples = [groups[label] for label in labels]
    _validate(samples)

    sizes = [len(sample) for sample in samples]
    means = [mean_vector(sample) for sample in samples]
    pooled_rows = [row for sample in samples for row in sample]
    grand_mean = mean_vector(pooled_rows)
    p, g, n_total = len(grand_mean), len(samples), len(pooled_rows)

    between = linalg.zeros(p, p)
    for size, mean in zip(sizes, means):
        deviation = [m - c for m, c in zip(mean, grand_mean)]
        between = linalg.add(between, linalg.scale(linalg.outer(deviation, deviation), size))

    within = linalg.zeros(p, p)
    for sample, mean in zip(samples, means):
        within = linalg.add(within, sscp(sample, mean))

    total = linalg.add(between, within)
    det_within = linalg.determinant(within)
    det_total = linalg.determinant(total)
    wilks = det_within / det_total

    f_statistic, df1, df2 = rao_f(wilks, p, g, n_total)
    bartlett_df = p * (g - 1)
    bartlett_chi2 = -(n_total - 1 - (p + g) / 2.0) * math.log(wilks)

    return ManovaResult(
        labels=labels,
        sizes=sizes,
        means=means,
        grand_mean=grand_mean,
        group_covariances=[covariance(sample) for sample in samples],
        between=between,
        within=within,
        total=total,
        pooled_covariance=linalg.scale(within, 1.0 / (n_total - g)),
        det_within=det_within,
        det_total=det_total,
        wilks=wilks,
        f_statistic=f_statistic,
        df1=df1,
        df2=df2,
        f_critical=dist.f_ppf(1.0 - alpha, df1, df2),
        p_value=dist.f_sf(f_statistic, df1, df2),
        bartlett_chi2=bartlett_chi2,
        bartlett_df=bartlett_df,
        chi2_critical=dist.chi2_ppf(1.0 - alpha, bartlett_df),
        bartlett_p_value=dist.chi2_sf(bartlett_chi2, bartlett_df),
        alpha=alpha,
    )


def univariate_tests(result):
    df1 = result.g - 1
    df2 = result.n_total - result.g
    critical = dist.f_ppf(1.0 - result.alpha, df1, df2)
    tests = []
    for i in range(result.p):
        between_ss = result.between[i][i]
        within_ss = result.within[i][i]
        f_statistic = (between_ss / df1) / (within_ss / df2)
        tests.append(UnivariateTest(
            variable=i,
            between_ss=between_ss,
            within_ss=within_ss,
            f_statistic=f_statistic,
            df1=df1,
            df2=df2,
            f_critical=critical,
            p_value=dist.f_sf(f_statistic, df1, df2),
        ))
    return tests


def bonferroni_critical_t(result):
    tail = result.alpha / (result.p * result.g * (result.g - 1))
    return dist.t_ppf(1.0 - tail, result.n_total - result.g)


def bonferroni_intervals(result):
    t_value = bonferroni_critical_t(result)
    df = result.n_total - result.g
    intervals = []
    for k, l in combinations(range(result.g), 2):
        for i in range(result.p):
            variance = result.within[i][i] / df * (1.0 / result.sizes[k] + 1.0 / result.sizes[l])
            intervals.append(BonferroniInterval(
                first=result.labels[k],
                second=result.labels[l],
                variable=i,
                difference=result.means[k][i] - result.means[l][i],
                half_width=t_value * math.sqrt(variance),
            ))
    return intervals


def _validate(samples):
    if len(samples) < 2:
        raise ValueError("at least two groups are required")
    dimension = len(samples[0][0])
    for sample in samples:
        if len(sample) < 2:
            raise ValueError("each group needs at least two observations")
        if any(len(row) != dimension for row in sample):
            raise ValueError("all observations must have the same number of variables")
