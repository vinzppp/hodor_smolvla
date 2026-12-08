"""Pod-only extension of tools/memory_demand.py for VideoUnmask, ButtonUnmask, ButtonUnmaskSwap.

Replays the first N HDF5 demos of a task (no replay cache is written), and computes the same per-episode
row as memory_demand.row_from, plus:
  t_first_policy      first policy frame (memory_demand's t* for Video tasks)
  t_pick              first frame of the first 'pick up the container' subgoal (h5 simple_subgoal)
  t_star_rule         'first_policy' (Video tasks, as for VideoUnmaskSwap) or 'first_pick' (Button tasks:
                      the cubes are covered and swapped while the robot presses the buttons, so the first
                      policy frame comes before any hiding)
  true_container      container node covering the target
  frozen_nearest_container / bound_nearest_container
                      container whose full-oracle xy at t* is nearest (world, m) to the rule's target xy
  frozen_wrong_container / bound_wrong_container   nearest container != true container
  frozen_m / bound_m  the errors in metres

    python memory_demand_ext.py --task VideoUnmask --episodes 100 --workers 6 --h5-dir DIR
    python memory_demand_ext.py --task VideoUnmask --split test --episodes 50
"""

import argparse
import csv
import shutil
import sys
import tarfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sg_pilot as sg  # noqa: E402
import memory_demand as md  # noqa: E402

H5 = None
TASK = None


def get_h5(task: str, h5_dir: Path) -> Path:
    """sg.download_h5, but extracting with a plain copy (no chmod), so it also works on a FUSE volume."""
    from huggingface_hub import hf_hub_download

    name = f"record_dataset_{task}.h5"
    h5_path = h5_dir / name
    if h5_path.exists():
        return h5_path
    archive = Path(hf_hub_download(sg.H5_REPO, name + ".tar.xz", repo_type="dataset",
                                   local_dir=str(Path("/root/h5_archives"))))
    tmp = h5_path.with_suffix(".part")
    with tarfile.open(archive, "r:xz") as tf:
        assert tf.getnames() == [name], tf.getnames()
        with tf.extractfile(name) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, 64 << 20)
    tmp.rename(h5_path)
    archive.unlink()
    return h5_path


def nearest_container(xy, rep, full_xyz, t):
    bins = [o["node"] for o in rep.scene["objects"] if o["label_id"] == 0]
    if not np.all(np.isfinite(xy)):
        return -1
    d = [np.linalg.norm(full_xyz[t, b, :2] - xy[:2]) if np.all(np.isfinite(full_xyz[t, b, :2])) else np.inf
         for b in bins]
    return int(bins[int(np.argmin(d))]) if np.isfinite(min(d)) else -1


def row(rep, t_star, extra):
    targets = sg.target_cube_nodes(rep.scene, rep.task_goal)
    active = sg.active_targets(rep, targets)
    tg = int(active[t_star])
    og, full_xyz = sg.oracle_graph(rep)
    gated = og.copy()
    gated[gated[..., sg.F_HIDDEN] == 1, sg.F_U: sg.F_Z + 1] = np.nan
    grip_w = rep.gripper_state.sum(1)
    frozen_g, _ = sg.apply_rule(gated, "frozen", grip_w, rep.ee_xyz, rep.K_front, rep.E_front)
    bound_g, _ = sg.apply_rule(gated, "bound", grip_w, rep.ee_xyz, rep.K_front, rep.E_front)
    pxf, mf = sg.target_error(frozen_g, full_xyz, active, rep.K_front, rep.E_front)
    pxb, mb = sg.target_error(bound_g, full_xyz, active, rep.K_front, rep.E_front)
    hidden = og[:, tg, sg.F_HIDDEN] == 1
    seen = np.nonzero(~hidden)[0]
    after = np.nonzero(hidden & (np.arange(len(hidden)) > (seen[0] if len(seen) else -1)))[0]
    t_hide = int(after[0]) if len(after) else -1
    disp = float("nan")
    if t_hide >= 0 and np.all(np.isfinite(full_xyz[[t_hide, t_star], tg])):
        uv0 = sg.project_points(full_xyz[t_hide, tg], rep.K_front, rep.E_front[t_hide])[0]
        uv1 = sg.project_points(full_xyz[t_star, tg], rep.K_front, rep.E_front[t_star])[0]
        disp = float(np.linalg.norm(uv1 - uv0))
    true_c = int(rep.scene["cube_to_bin"][tg]) if tg in rep.scene["cube_to_bin"] else \
        int(rep.scene["cube_to_bin"].get(str(tg), -1))
    fz = nearest_container(frozen_g[t_star, tg, sg.F_X: sg.F_Z + 1], rep, full_xyz, t_star)
    bd = nearest_container(bound_g[t_star, tg, sg.F_X: sg.F_Z + 1], rep, full_xyz, t_star)
    r = dict(
        episode=rep.episode, n_targets=len(targets), n_containers=rep.scene["n_bins"], target=tg,
        target_text=rep.scene["objects"][tg]["text"], t_hide=t_hide, t_star=t_star,
        hidden_at_t_star=bool(hidden[t_star]), disp_px=disp, frozen_px=float(pxf[t_star]),
        bound_px=float(pxb[t_star]), gap_px=float(pxf[t_star] - pxb[t_star]),
        moved=bool(disp >= md.MOVED_PX), status=rep.status,
    )
    r.update(extra)
    r.update(true_container=true_c, frozen_nearest_container=fz, frozen_wrong_container=bool(fz != true_c),
             bound_nearest_container=bd, bound_wrong_container=bool(bd != true_c),
             frozen_m=float(mf[t_star]), bound_m=float(mb[t_star]), n_frames=len(rep.front_rgb))
    return r


def train_ep(ep):
    import h5py
    global H5
    if H5 is None:
        H5 = h5py.File(H5_PATH, "r")
    t0 = time.time()
    h = sg.read_h5_episode(H5, ep)
    keep = [(v is False or not v) and a is not None for a, v in zip(h["joint_action"], h["is_video_demo"])]
    acts = sg.policy_actions(h)
    subs = [s for s, k in zip(h["simple_subgoal"], keep) if k]
    assert len(subs) == len(acts)
    rep = sg.replay_episode(TASK, ep, acts)
    k_pick = next((k for k, s in enumerate(subs) if "pick up the container" in s.lower()), None)
    t_first = int(rep.policy_frame[0])
    t_pick = int(rep.policy_frame[k_pick]) if k_pick is not None and k_pick < len(rep.policy_frame) else -1
    video = TASK.startswith("Video")
    t_star = t_first if video else t_pick
    extra = dict(t_first_policy=t_first, t_pick=t_pick, t_star_rule="first_policy" if video else "first_pick",
                 first_subgoals=" | ".join(dict.fromkeys(subs))[:200], secs=0.0)
    if t_star < 0:
        return dict(episode=ep, status=f"no pick subgoal: {extra['first_subgoals']}", **extra)
    r = row(rep, t_star, extra)
    r["secs"] = round(time.time() - t0, 1)
    return r


def test_ep(ep):
    t0 = time.time()
    rep = sg.replay_episode(TASK, ep, np.zeros((0, 8), np.float32), split="test")
    t = len(rep.front_rgb) - 1
    r = row(rep, t, dict(t_first_policy=t, t_pick=-1, t_star_rule="last_reset_frame", first_subgoals="", secs=0.0))
    r["secs"] = round(time.time() - t0, 1)
    return r


def init(task, h5_path):
    global TASK, H5_PATH
    TASK, H5_PATH = task, h5_path


def fmt(r):
    if "frozen_px" not in r:
        return f"ep {r['episode']:3d}  FAILED {r['status']}"
    return (f"ep {r['episode']:3d}  targets {r['n_targets']}  {r['target_text']:10s}  hide {r['t_hide']:4d}  "
            f"t* {r['t_star']:4d} ({r['t_star_rule']})  hidden {int(r['hidden_at_t_star'])}  disp {r['disp_px']:6.1f}  "
            f"frozen {r['frozen_px']:6.1f}  bound {r['bound_px']:6.1f}  gap {r['gap_px']:6.1f}  "
            f"wrong-container frozen {int(r['frozen_wrong_container'])} bound {int(r['bound_wrong_container'])}  "
            f"{r['status']}  {r['secs']} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--h5-dir", default="/root/h5")
    ap.add_argument("--out", default="/root/logs/memory_check")
    ap.add_argument("--delete-h5", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.split == "train":
        import h5py
        h5_dir = Path(a.h5_dir)
        h5_dir.mkdir(parents=True, exist_ok=True)
        h5_path = get_h5(a.task, h5_dir)
        print(f"h5 ready: {h5_path} ({h5_path.stat().st_size / 1e9:.1f} GB) after {time.time() - t0:.0f} s", flush=True)
        with h5py.File(h5_path, "r") as f:
            eps = sg.h5_episode_indices(f)
        print(f"{len(eps)} episodes in h5; using the first {a.episodes}", flush=True)
        eps, fn, name = eps[: a.episodes], train_ep, f"{a.task}_memory_demand.csv"
    else:
        h5_path, eps, fn, name = None, list(range(a.episodes)), test_ep, f"{a.task}_test_memory_demand.csv"
    t1 = time.time()
    rows = []
    with Pool(a.workers, initializer=init, initargs=(a.task, h5_path)) as pool:
        for r in pool.imap(fn, eps):
            rows.append(r)
            print(fmt(r), flush=True)
    ok = [r for r in rows if "frozen_px" in r]
    keys = list(ok[0]) if ok else list(rows[0])
    with open(out / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    md.summary(ok, f"{a.task} {a.split}, all")
    for lab, sel in [("moved (disp >= 10 px)", lambda r: r["moved"]), ("not moved", lambda r: not r["moved"]),
                     ("one target", lambda r: r["n_targets"] == 1), ("two targets", lambda r: r["n_targets"] == 2)]:
        sub = [r for r in ok if sel(r)]
        if sub:
            md.summary(sub, f"{a.task} {a.split}, {lab}")
    print(f"\nnot hidden at t*: {[r['episode'] for r in ok if not r['hidden_at_t_star']] or 'none'}")
    print(f"failed rows: {[r['episode'] for r in rows if 'frozen_px' not in r] or 'none'}")
    print(f"status != success: {[(r['episode'], r['status']) for r in ok if r['status'] != 'success'] or 'none'}")
    print(f"frozen nearest the wrong container: {sum(r['frozen_wrong_container'] for r in ok)} of {len(ok)}; "
          f"bound: {sum(r['bound_wrong_container'] for r in ok)} of {len(ok)}")
    print(f"replay+analysis {time.time() - t1:.0f} s, total {time.time() - t0:.0f} s ({a.workers} workers)")
    print(f"per-episode table: {out / name}")
    if a.delete_h5 and h5_path is not None:
        h5_path.unlink()
        print(f"deleted {h5_path}")


if __name__ == "__main__":
    main()
