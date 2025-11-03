# scen_convertor.py
import argparse
from pathlib import Path

# ---------- Helpers ----------

def read_map(map_path: Path):
    with map_path.open('r', encoding='utf-8') as f:
        lines = [l.rstrip('\n') for l in f]
    # MovingAI .map often has a header; grid starts after the line 'map'
    try:
        start_idx = lines.index('map') + 1
        grid = lines[start_idx:]
    except ValueError:
        grid = lines
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    return rows, cols, grid  # list[str] of '.' and '@'

def iter_scen_lines(scen_path: Path):
    with scen_path.open('r', encoding='utf-8') as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith('version') or line.startswith('map '):
                continue
            yield line

def parse_scen_line(line: str):
    """
    Robust parser:
    <...> <sx> <sy> <gx> <gy> <optlen>
    We parse from the end so column shifts / tabs don't matter.
    Returns a dict with keys:
      mapfile, sx, sy, gx, gy, optlen
    (width/height are ignored; not needed for conversion)
    """
    p = line.split()
    if len(p) < 6:
        raise ValueError(f"Unexpected .scen format: {line}")
    try:
        optlen = float(p[-1])
        sx, sy, gx, gy = map(int, p[-5:-1])
    except Exception as e:
        raise ValueError(f"Cannot parse numeric fields in SCEN line: {line}") from e

    # map filename is typically at index 1
    mapfile = p[1]
    return {
        'mapfile': mapfile,
        'sx': sx, 'sy': sy, 'gx': gx, 'gy': gy,
        'optlen': optlen
    }

def write_instance(out_path: Path, rows: int, cols: int, grid, starts_goals):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w', encoding='utf-8') as out:
        out.write(f"{rows} {cols}\n")
        for r in range(rows):
            out.write(" ".join(grid[r]) + "\n")  # your loader accepts spaces
        out.write(f"{len(starts_goals)}\n")
        for (sr, sc, gr, gc) in starts_goals:
            out.write(f"{sr} {sc} {gr} {gc}\n")

def resolve_map_path(maps_dir_or_file: Path, mapfile_in_scen: str) -> Path:
    if maps_dir_or_file.is_file():
        # User passed a single .map file; use it for all scen files.
        return maps_dir_or_file
    return maps_dir_or_file / mapfile_in_scen

# ---------- Conversion of one .scen file ----------

def convert_one(scen_path: Path, maps_dir: Path, out_dir: Path, num_agents: int):
    # First non-empty scen line to get mapfile name
    first_line = None
    for line in iter_scen_lines(scen_path):
        first_line = line
        break
    if first_line is None:
        print(f"[skip] empty scen: {scen_path.name}")
        return

    meta = parse_scen_line(first_line)
    map_path = resolve_map_path(maps_dir, meta['mapfile'])
    if not map_path.exists():
        print(f"[skip] missing map: {map_path} (for {scen_path.name})")
        return

    rows, cols, grid = read_map(map_path)

    # Collect up to num_agents valid (start,goal) pairs
    sg = []
    for line in iter_scen_lines(scen_path):
        m = parse_scen_line(line)
        # Convert (x,y)=(col,row) to (row,col)
        sr, sc = m['sy'], m['sx']
        gr, gc = m['gy'], m['gx']
        # Bounds & obstacles
        if not (0 <= sr < rows and 0 <= sc < cols and 0 <= gr < rows and 0 <= gc < cols):
            continue
        if grid[sr][sc] == '@' or grid[gr][gc] == '@':
            continue
        sg.append((sr, sc, gr, gc))
        if len(sg) >= num_agents:
            break

    if not sg:
        print(f"[skip] no valid (start,goal) pairs in {scen_path.name}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{Path(meta['mapfile']).stem}__{scen_path.stem}__{len(sg)}agents.txt"
    write_instance(out_path, rows, cols, grid, sg)
    print(f"[ok] {scen_path.name} -> {out_path.name} ({len(sg)} agents)")

# ---------- CLI ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scen_dir", required=True, help="Folder with .scen files")
    ap.add_argument("--maps_dir", required=True, help="Folder with .map files OR a single .map file")
    ap.add_argument("--out_dir", required=True, help="Where to write .txt instances")
    ap.add_argument("--agents", type=int, default=5, help="#agents per output instance")
    args = ap.parse_args()

    scen_dir = Path(args.scen_dir)
    maps_dir = Path(args.maps_dir)
    out_dir  = Path(args.out_dir)

    if not scen_dir.exists():
        raise SystemExit(f"scen_dir does not exist: {scen_dir}")

    for scen_path in sorted(scen_dir.glob("*.scen")):
        convert_one(scen_path, maps_dir, out_dir, args.agents)

if __name__ == "__main__":
    main()
