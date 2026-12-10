from manova import analysis

WIDTH = 64


def render(variables, result):
    lines = []
    lines += _title("1. Veri ve Ortalama Vektörleri")
    lines.append(f"k = {result.g} grup, p = {result.p} değişken, N = {result.n_total} gözlem")
    lines.append("")
    for label, size, mean in zip(result.labels, result.sizes, result.means):
        lines.append(f"  x̄_{label} (n={size}) = {_vector(mean)}")
    lines.append(f"  x̄ (genel)   = {_vector(result.grand_mean)}")

    lines += _title("2. Grup Kovaryans Matrisleri S_i")
    for label, cov in zip(result.labels, result.group_covariances):
        lines += _matrix(f"S_{label}", cov)

    lines += _title("3. Kareler ve Çapraz Çarpımlar Matrisleri")
    lines += _matrix("B (gruplar arası)", result.between)
    lines += _matrix("W (gruplar içi)", result.within)
    lines += _matrix("T = B + W", result.total)
    lines += _matrix(f"S_pooled = W / (N - k) = W / {result.n_total - result.g}", result.pooled_covariance)

    lines += _title("4. Hipotez Testi (Σ1 = Σ2 = Σ3 varsayımı ile)")
    lines.append("  H0: μ1 = μ2 = μ3  (ortalama vektörleri aynı)")
    lines.append("  H1: en az bir μj farklı")
    lines.append("")
    lines.append(f"  |W| = {result.det_within:.4f}")
    lines.append(f"  |T| = |B + W| = {result.det_total:.4f}")
    lines.append(f"  Λ = |W| / |B + W| = {result.wilks:.6f}")
    lines.append("")
    lines.append("  p = 2 için kesin dönüşüm:")
    lines.append("  F = [(1 - √Λ) / √Λ] · [(N - k - 1) / (k - 1)]")
    lines.append(f"  F = {result.f_statistic:.4f}   sd = ({result.df1:g}, {result.df2:g})")
    lines.append(f"  F_tablo(α = {result.alpha}) = {result.f_critical:.4f}")
    lines.append(f"  p-değeri = {result.p_value:.3e}")
    lines.append("")
    lines.append("  Bartlett yaklaşımı: χ² = -[N - 1 - (p + k) / 2] · ln Λ")
    lines.append(
        f"  χ² = {result.bartlett_chi2:.4f}   sd = {result.bartlett_df}   "
        f"χ²_tablo = {result.chi2_critical:.4f}   p = {result.bartlett_p_value:.3e}"
    )
    lines.append("")
    comparison = ">" if result.reject_null else "≤"
    verdict = "H0 RED edilir" if result.reject_null else "H0 KABUL edilir"
    lines.append(f"  Karar: F = {result.f_statistic:.4f} {comparison} {result.f_critical:.4f}  →  {verdict}")
    if result.reject_null:
        lines.append("  Boya formüllerinin ortalama vektörleri arasında anlamlı fark vardır.")
    else:
        lines.append("  Boya formüllerinin ortalama vektörleri arasında anlamlı fark yoktur.")

    if result.reject_null:
        lines += _follow_up(variables, result)
    return "\n".join(lines)


def _follow_up(variables, result):
    lines = _title("5. Farklılığa Neden Olan Karakteristik")
    lines.append("  a) Tek değişkenli ANOVA: F_i = [B_ii / (k - 1)] / [W_ii / (N - k)]")
    lines.append("")
    for test in analysis.univariate_tests(result):
        mark = "anlamlı" if test.significant else "anlamsız"
        lines.append(
            f"  {variables[test.variable]}: F = {test.f_statistic:8.4f}  sd = ({test.df1}, {test.df2})  "
            f"F_tablo = {test.f_critical:.4f}  p = {test.p_value:.2e}  → {mark}"
        )
    lines.append("")
    t_value = analysis.bonferroni_critical_t(result)
    lines.append("  b) Bonferroni eşzamanlı güven aralıkları:")
    lines.append("     (x̄_ki - x̄_li) ± t_{N-k}(α / (p·k·(k-1))) · √[(W_ii / (N - k)) · (1/n_k + 1/n_l)]")
    lines.append(f"     t = {t_value:.4f}")
    lines.append("")
    responsible = set()
    for interval in analysis.bonferroni_intervals(result):
        name = variables[interval.variable]
        mark = "fark var" if interval.significant else "-"
        lines.append(
            f"  μ_{interval.first} - μ_{interval.second} [{name}]: {interval.difference:7.3f}  "
            f"[{interval.lower:7.3f}, {interval.upper:7.3f}]  {mark}"
        )
        if interval.significant:
            responsible.add(interval.variable)
    lines.append("")
    if responsible:
        lines.append(f"  Sonuç: Farklılığa neden olan karakteristik(ler): {', '.join(variables[i] for i in sorted(responsible))}")
    else:
        lines.append("  Sonuç: Hiçbir ikili karşılaştırma tek başına anlamlı değildir.")
    return lines


def _title(text):
    return ["", "=" * WIDTH, text, "=" * WIDTH]


def _vector(values):
    return "[" + ", ".join(f"{v:.4f}" for v in values) + "]ᵀ"


def _matrix(name, matrix):
    lines = [f"  {name}:"]
    for row in matrix:
        lines.append("    [" + "  ".join(f"{value:12.4f}" for value in row) + " ]")
    return lines
