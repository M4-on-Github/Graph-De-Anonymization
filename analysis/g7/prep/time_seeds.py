import sys, time
from pathlib import Path
sys.path.insert(0, "scripts")
import g5_ablation_driver as drv, g5_seed_files
from adv_gd import load_pair
pair = Path("runs/sweep_nominal/cit-HepTh_b10_s0").resolve()
loaded = load_pair(pair)
rows = drv.feature_subset_rows()
t0 = time.time()
paths = g5_seed_files.write_feature_seed_files(pair, "hepth", {r: drv.feature_row_features(r) for r in rows}, out_dir=Path(sys.argv[1]), loaded=loaded, verbose=False)
print(f"{len(paths)} seed files in {time.time()-t0:.1f}s")
n = {r: len(p.read_text().splitlines()) for r, p in paths.items()}
print("seeds per subset: min", min(n.values()), "max", max(n.values()), "F111111", n["F111111"], "F000011", n["F000011"])
print("F111111 == pair g7_seeds copy:", paths["F111111"].read_text() == (pair/"g7_seeds/F111111.txt").read_text())
