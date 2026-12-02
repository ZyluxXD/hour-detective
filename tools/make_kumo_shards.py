import torch
from pathlib import Path
import sys

# put root on the system path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.config import WEIGHTS, SHARD_PATTERN

# load the model weights into memory
state_dict = torch.load(WEIGHTS / "regressor.pt", weights_only=True, map_location="cpu", mmap=True)
if (state_dict is not None) and (len(state_dict) > 0):
    print("Model regressor loaded successfully")

# store the weights as float16 so the repo fits under the 1 GB limit
# (kumo.py turns them back into float32 when it loads them)
assert all(t.dtype == torch.float32 for t in state_dict.values()), "Expected float32 weights"
state_dict = {key: tensor.half() for key, tensor in state_dict.items()}
assert all(torch.isfinite(t).all() for t in state_dict.values()), "A weight is too big for float16"

# get the total size in bytes
total_bytes = sum(t.numel() * t.element_size() for t in state_dict.values())
print(f"Total bytes after converting to float16: {total_bytes}")

# delete any preexisting shard files
for shard_file in WEIGHTS.glob(SHARD_PATTERN):
    shard_file.unlink()

# split into multiple shards
max_shard_bytes = 85 * 1024 * 1024
shards = [{}]
current_bytes = 0

for key, tensor in state_dict.items():
    tensor_bytes = tensor.numel() * tensor.element_size()
    if current_bytes + tensor_bytes > max_shard_bytes and len(shards[-1]) > 0:
        shards.append({})
        current_bytes = 0
    shards[-1][key] = tensor
    current_bytes += tensor_bytes

# save shards
shard_paths = []
for i, shard in enumerate(shards):
    name = SHARD_PATTERN.replace("*", str(i))
    out_path = WEIGHTS / name
    torch.save(shard, out_path)
    shard_paths.append(out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)  # disk size in MiB
    print(f"{name}: {len(shard)} keys ({size_mb:.2f} MiB)")

# verify
full_state_dict = {}
for path in shard_paths:
    full_state_dict.update(torch.load(path, weights_only=True, map_location="cpu", mmap=True))


def compare_state_dicts(sd1, sd2):
    # check if they both have the same keys
    if sd1.keys() != sd2.keys():
        return False

    # check each tensor value
    for k in sd1:
        v1, v2 = sd1[k], sd2[k]
        # handle tensors vs. non-tensor metadata if any exist
        if isinstance(v1, torch.Tensor) and isinstance(v2, torch.Tensor):
            if not torch.equal(v1, v2):
                return False
        elif v1 != v2:
            return False

    return True


if compare_state_dicts(state_dict, full_state_dict):
    print("State dicts match")
else:
    raise SystemExit("State dicts do not match")
