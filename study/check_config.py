"""Check frozen configuration and seed separation without running a simulator."""
import csv,json
from main_contract import verify_protocol
from study_paths import CONFIG

def rows(p):
    with p.open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f))

def check():
    cfg=verify_protocol();jobs=rows(CONFIG/"main_manifest_LOCKED.csv")
    development=rows(CONFIG.parent/"development"/"development_manifest.csv")
    ids={j["id"] for j in jobs};seeds={int(j["seed"]) for j in jobs}
    assert len(ids)==len(seeds)==len(jobs)==270
    assert not seeds & {int(j["seed"]) for j in development}
    assert sum(int(j["steps"]) for j in jobs)==cfg["workload"]["main_training_transitions"]
    cells=rows(CONFIG/"evaluation_cells.csv")
    assert len(cells)==len({c["cell_id"] for c in cells})==48
    return dict(policies=len(jobs),cells=len(cells),couplings=4,reset_blocks=12,
        scheduled_quartets=len(jobs)*len(cells)*4*12)
if __name__=="__main__":print(json.dumps(check(),indent=2))
