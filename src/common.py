import os, torch

VIDEO_DIR = os.environ.get("VIDEO_DIR", "data/videos")      # 1.mp4 ... 100.mp4
LABEL_DIR = os.environ.get("LABEL_DIR", "data/labels")      # BDD100K MOT json per video: {vid}.json
WORK = os.environ.get("WORK", "work")
PROPS = f"{WORK}/proposals.json"
TEACHER_PT = f"{WORK}/teacher_feats.pt"
GT_JSON = f"{WORK}/test_gt.json"

# Fixed sequential split (NO random split): 1-70 train, 71-100 test
N_VIDEOS, TRAIN_END = 100, 70
TRAIN_IDS = list(range(1, TRAIN_END + 1))
TEST_IDS = list(range(TRAIN_END + 1, N_VIDEOS + 1))
FRAMES_PER_VIDEO = 5          # 70*5 = 350 train, 30*5 = 150 test frames
STRIDE = 1

MIN_PIX, MAX_PIX = 128 * 28 * 28, 400 * 28 * 28   # keeps VLM token count small

SCENE_PROMPT = "Describe this driving scene: the vehicles, their positions relative to each other, and any hazards."
QUERY_PROMPT = "Identify the closest vehicle to the camera using its tracker ID if listed, and describe its position relative to the ego lane and nearby vehicles."


def build_prompt(task, objects):
    objs = "; ".join(f"#{o['id']} {o['cls']} {o['box']}" for o in objects[:12]) or "none"
    q = SCENE_PROMPT if task == "scene" else QUERY_PROMPT
    return f"Tracked objects (id class [x1,y1,x2,y2]): {objs}.\n{q}"


def chat_text(proc, prompt):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True)


def layer_ids(n_layers):
    return [round(f * n_layers) for f in (0.5, 0.75, 1.0)]


def pooled_feats(hidden_states, prompt_len):
    """Mean-pool answer-token hidden states at 3 depths -> [3, dim]. Pooling makes
    teacher/student alignment independent of sequence length."""
    ids = layer_ids(len(hidden_states) - 1)
    return torch.stack([hidden_states[i][0, prompt_len:].float().mean(0) for i in ids])
