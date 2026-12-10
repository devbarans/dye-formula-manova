def load_groups(path):
    with open(path, encoding="utf-8") as handle:
        lines = [line.strip() for line in handle if line.strip()]
    header = [cell.strip() for cell in lines[0].split(",")]
    variables = header[1:]
    groups = {}
    for number, line in enumerate(lines[1:], start=2):
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) != len(header):
            raise ValueError(f"line {number}: expected {len(header)} columns, got {len(cells)}")
        groups.setdefault(cells[0], []).append([float(value) for value in cells[1:]])
    return variables, groups
