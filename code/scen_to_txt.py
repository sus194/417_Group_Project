# tools/scen_to_txt.py
import sys
from pathlib import Path

def read_map(map_path):
    with open(map_path, 'r') as f:
        lines = [l.rstrip('\n') for l in f]
    # MovingAI .map has a header; grid starts after a line "map"
    try:
        start_idx = lines.index('map') + 1
        grid = lines[start_idx:]
    except ValueError:
        grid = lines
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    return rows, cols, grid  # list[str] of '.' and '@'

def iter_scen_lines(scen_path):
    with open(scen_path, 'r') as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith('version') or line.startswith('map '):
                continue
            yield line

def parse_scen_line(line):
    # Robust: parse from the end
    # <...> <sx> <sy> <gx> <gy> <optlen>
    p = line.split()
    if len(p) < 6:
        raise ValueError(f"Unexpected .scen format: {line}")
    try:
        optlen = float(p[-1])
        sx, sy, gx, gy = map(int, p[-5:-1])
    except Exception as e:
        raise ValueError(f"Cannot parse SCEN numeric fields in: {line}") from e
    mapfile = p[1]  # typical MovingAI layout
    return mapfile, sx, sy, gx, gy, optlen

def write_instance(out_path, rows, cols, grid, starts_goals):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as out:
        out.write(f"{rows} {cols}\n")
        for r in range(rows):
            out.write(" ".join(grid[r]) + "\n")  # spaces ok for your parser
        out.write(f"{len(starts_goals)}\n")
        for (sr, sc, gr, gc) in starts_goals:
            out.write(f"{sr} {sc} {gr} {gc}\n")

def main(map_file, scen_file, out_file, num_agents):
    rows, cols, grid = read_map(map_file)

    sg = []
    for line in iter_scen_lines(scen_file):
        mfile, w, h, sx, sy, gx, gy = parse_scen_line(line)
        # Convert (x,y)=(col,row) -> (row,col)
        sr, sc = sy, sx
        gr, gc = gy, gx
        # Skip invalid/out-of-bounds/obstacle cells
        if not (0 <= sr < rows and 0 <= sc < cols and 0 <= gr < rows and 0 <= gc < cols):
            continue
        if grid[sr][sc] == '@' or grid[gr][gc] == '@':
            continue
        sg.append((sr, sc, gr, gc))
        if len(sg) >= num_agents:
            break

    if not sg:
        raise RuntimeError("No valid (start,goal) pairs found. Check obstacles / num_agents.")

    write_instance(out_file, rows, cols, grid, sg)
    print(f"Wrote {len(sg)} agents to {out_file}")

if __name__ == "__main__":
    if len(sys.argv) < 5:
        print("Usage: python tools/scen_to_txt.py <map_file> <scen_file> <out_file> <num_agents>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
