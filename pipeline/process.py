"""Turn every photo in inbox/ into a textured, rigged 3D model.

Runs on GitHub Actions. The heavy lifting happens on free Hugging Face GPUs:
  1. tencent/Hunyuan3D-2.1          photo -> textured GLB
  2. jasongzy/Make-It-Animatable    GLB   -> rigged GLB + FBX (Mixamo skeleton)
Progress is written to status/<id>.json and pushed, so the web page can show it.
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

from gradio_client import Client, handle_file

HF_TOKEN = os.environ.get("HF_TOKEN") or sys.exit("HF_TOKEN secret is missing")
GEN_SPACE = os.environ.get("GEN_SPACE", "tencent/Hunyuan3D-2.1")
RIG_SPACE = os.environ.get("RIG_SPACE", "jasongzy/Make-It-Animatable")
MAX_WAIT_IN_JOB = 4.5 * 3600  # longer waits are left to the next scheduled run
QUOTA_RE = re.compile(r"Try again in (\d+):(\d+):(\d+)")


# ------------------------------------------------------------------ git
def git(*args, check=True):
    return subprocess.run(["git", *args], check=check, capture_output=True, text=True)


def push(msg):
    git("add", "-A", "status", "results")
    if git("diff", "--cached", "--quiet", check=False).returncode == 0:
        return
    git("commit", "-m", msg)
    for i in range(5):
        if git("pull", "--rebase", "-X", "theirs", check=False).returncode == 0 and \
                git("push", check=False).returncode == 0:
            return
        time.sleep(3 * (i + 1))
    print("push failed:", msg)


# ------------------------------------------------------------------ status
def status_path(jid):
    return f"status/{jid}.json"


def read_status(jid):
    try:
        return json.load(open(status_path(jid)))
    except Exception:
        return None


def write_status(jid, msg=None, **kw):
    s = read_status(jid) or {"id": jid, "created": time.time(), "files": [], "note": ""}
    s.update(kw)
    s["updated"] = time.time()
    os.makedirs("status", exist_ok=True)
    json.dump(s, open(status_path(jid), "w"), indent=1)
    push(msg or f"{jid}: {s.get('status')} {s.get('stage') or ''}".strip())
    return s


# ------------------------------------------------------------------ HF calls
def client(space, d):
    try:
        return Client(space, hf_token=HF_TOKEN, verbose=False, download_files=d)
    except TypeError:
        return Client(space, token=HF_TOKEN, verbose=False, download_files=d)


class LaterRun(Exception):
    """Daily free GPU limit used up for longer than this job can wait."""


def with_retries(jid, label, fn):
    errors = 0
    while True:
        try:
            return fn()
        except Exception as e:
            msg = str(e)
            print(f"[{jid}] {label}: {msg[:400]}")
            m = QUOTA_RE.search(msg)
            if m:
                wait = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) + 120
                resume = time.time() + wait
                write_status(jid, status="waiting", resume_at=resume,
                             note="Free daily GPU limit used up. It continues by itself when it resets.")
                if wait > MAX_WAIT_IN_JOB:
                    raise LaterRun()
                time.sleep(wait)
                write_status(jid, status="running", resume_at=None, stage_started=time.time(), note="")
                continue
            if "ZeroGPU" in msg and ("quota" in msg or "limit" in msg):
                # daily limit hit but no reset time given: let the next scheduled run (every 3h) retry
                write_status(jid, status="waiting", resume_at=time.time() + 2.5 * 3600,
                             note="Free daily GPU limit used up. It tries again by itself every few hours.")
                raise LaterRun()
            if "larger than the maximum allowed" in msg:
                raise
            errors += 1
            if errors >= 3:
                raise
            write_status(jid, note=f"{label} hiccup, retrying ({errors}/2)…")
            time.sleep(30 * errors)


def make_model(jid, photo, d):
    def run():
        r = client(GEN_SPACE, d).predict(
            image=handle_file(photo), steps=30, guidance_scale=5.0, seed=1234, octree_resolution=256,
            check_box_rembg=True, num_chunks=8000, randomize_seed=True, api_name="/generation_all")
        out = r[1]["value"] if isinstance(r[1], dict) else r[1]
        return out
    return with_retries(jid, "3D model", run)


def rig_model(jid, glb, d):
    def run():
        job = client(RIG_SPACE, d).submit(handle_file(glb), param_11=None, api_name="/pipeline")
        while not job.done():
            time.sleep(2)
        job.result()
        rigged = fbx = None
        for out in job.outputs():
            for v in out if isinstance(out, (list, tuple)) else [out]:
                p = v.get("value") if isinstance(v, dict) else v
                if isinstance(p, str):
                    if p.endswith(".fbx"):
                        fbx = p
                    elif os.path.basename(p) == "model.glb":
                        rigged = p
        if not rigged:
            raise RuntimeError("rigging returned no model")
        return rigged, fbx
    return with_retries(jid, "Rigging", run)


# ------------------------------------------------------------------ main
def process(jid, photo):
    out_dir = f"results/{jid}"
    os.makedirs(out_dir, exist_ok=True)
    d = tempfile.mkdtemp()
    s = read_status(jid) or {}

    if not os.path.exists(f"{out_dir}/model.glb"):
        write_status(jid, status="running", stage="3d", stage_started=time.time(), note="")
        shutil.copy(make_model(jid, photo, d), f"{out_dir}/model.glb")
        write_status(jid, stage="rig", stage_started=time.time(), files=["model.glb"], note="",
                     msg=f"{jid}: 3D model ready")
    else:
        write_status(jid, status="running", stage="rig", stage_started=time.time(), note="")

    src = os.path.join(d, "model.glb")  # rigging names its output after the input file
    shutil.copy(f"{out_dir}/model.glb", src)
    try:
        rigged, fbx = rig_model(jid, src, d)
        shutil.copy(rigged, f"{out_dir}/rigged.glb")
        files = ["rigged.glb", "model.glb"]
        if fbx:
            shutil.copy(fbx, f"{out_dir}/rigged.fbx")
            files.append("rigged.fbx")
        write_status(jid, status="done", stage=None, files=files, note="", finished=time.time(),
                     msg=f"{jid}: done")
    except LaterRun:
        raise
    except Exception as e:
        write_status(jid, status="done", stage=None, files=["model.glb"], finished=time.time(),
                     note=f"Rigging failed, but the 3D model is ready. ({str(e)[:150]})")


def main():
    git("config", "user.name", "photo-to-3d bot")
    git("config", "user.email", "actions@users.noreply.github.com")
    while True:
        git("pull", "--rebase", check=False)
        pending = []
        for photo in sorted(glob.glob("inbox/*")):
            if not photo.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                continue
            jid = os.path.splitext(os.path.basename(photo))[0]
            s = read_status(jid)
            if s and s.get("status") in ("done", "failed"):
                continue
            if s and s.get("status") == "waiting" and (s.get("resume_at") or 0) > time.time() + 300:
                continue
            pending.append((jid, photo))
        if not pending:
            print("nothing to do")
            return
        jid, photo = pending[0]
        try:
            process(jid, photo)
        except LaterRun:
            print("quota: leaving the rest for a later run")
            return
        except Exception as e:
            write_status(jid, status="failed", stage=None, note=str(e)[:300])


if __name__ == "__main__":
    main()
