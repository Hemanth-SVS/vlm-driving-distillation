import glob, os, sys, csv, subprocess
from concurrent.futures import ThreadPoolExecutor
SRC, OUT, MAP = sys.argv[1], sys.argv[2], sys.argv[3]
N, TRAIN_END = 100, 70
cnt = {}
for f in glob.glob(f"{SRC}/**/*.jpg", recursive=True):
    d = os.path.dirname(f); cnt[d] = cnt.get(d, 0) + 1
seqs = sorted(cnt)[:N]                      # deterministic: first 100 sequences, alphabetical
os.makedirs(OUT, exist_ok=True)
def run(a):
    i, d = a
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "5", "-pattern_type", "glob",
                    "-i", f"{d}/*.jpg", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", f"{OUT}/{i}.mp4"], check=True)
with ThreadPoolExecutor(4) as ex:
    list(ex.map(run, enumerate(seqs, 1)))
with open(MAP, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["number", "sequence", "split", "frames"])
    for i, d in enumerate(seqs, 1):
        w.writerow([i, os.path.basename(d), "train" if i <= TRAIN_END else "test", cnt[d]])
print(len(seqs), "videos written to", OUT)
