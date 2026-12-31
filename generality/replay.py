"""Standalone verifier for Main Table 5, Fig. 8, and Supplement Tables S112-S114
(5 open-source vision families incl. YOLO11n + learnable MLP-Cell & Token Cross-Attn)."""
from pathlib import Path
import csv

HERE = Path(__file__).resolve().parent
BBS = ("vjepa21", "dinov2_vitb14", "resnet50_l3", "convnext_tiny", "yolo11n")


def read_rows(name):
    with (HERE / name).open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    sp = read_rows("spatial_generality.csv")
    sc = read_rows("shortcut_bm_generality.csv")
    la = read_rows("learnable_attn_bm.csv")
    assert len(sp) == 10 and len(sc) == 80 and len(la) == 40

    sp80 = {r["backbone"]: r for r in sp if int(r["budget"]) == 80}
    for bb in BBS:
        assert float(sp80[bb]["sketch_gain_over_J1"]) > 3.0
        assert float(sp80[bb]["shuf_drop"]) > 22.0
        r_bm = [r for r in sc if r["backbone"] == bb and r["method"] == "Top_bm" and int(r["budget"]) == 16][0]
        assert float(r_bm["flip_full_pct"]) == 0.0
        for arch in ("mlp_cell", "cross_attn"):
            for b in (16, 80):
                ra = [r for r in la if r["backbone"] == bb and r["arch"] == arch and int(r["budget"]) == b and r["mode"] == "additive"][0]
                rb = [r for r in la if r["backbone"] == bb and r["arch"] == arch and int(r["budget"]) == b and r["mode"] == "bm"][0]
                assert float(rb["flip_full_pct"]) < float(ra["flip_full_pct"])

    print("generality/replay.py PASSED: all 5 open-source families (incl. YOLO11n) x (spatial + KRR _bm + learnable MLP/Cross-Attn) verified!")


if __name__ == "__main__":
    main()
